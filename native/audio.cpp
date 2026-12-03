#include "audio.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <map>
#include <stdexcept>
#include <vector>
#ifdef __APPLE__
#include <AudioToolbox/AudioToolbox.h>
#include <CoreFoundation/CoreFoundation.h>
#endif

namespace sputnik_audio {
namespace {
void check(bool valid, const char *message) { if (!valid) throw std::invalid_argument(message); }
uint16_t u16(const uint8_t *p) { return uint16_t(p[0]) | uint16_t(p[1]) << 8; }
uint32_t u32(const uint8_t *p) { return uint32_t(u16(p)) | uint32_t(u16(p + 2)) << 16; }
void read_exact(std::istream &in, void *data, size_t count) {
  if (!in.read(static_cast<char *>(data), static_cast<std::streamsize>(count)))
    throw std::runtime_error("truncated WAV file");
}
// TEDLIUM distributes uncompressed 16-bit NIST SPHERE recordings. Keep range
// reads and endian conversion here with the other file/codec boundaries.
class SphereReader final : public Reader {
  std::ifstream file;
  int64_t data_start = 0, position = 0;
  bool big_endian = false;
public:
  explicit SphereReader(const std::string &path) : file(path, std::ios::binary) {
    check(file.good(), "cannot open SPHERE audio");
    char magic[8]; read_exact(file, magic, 8);
    check(!std::memcmp(magic, "NIST_1A\n", 8), "invalid SPHERE signature");
    std::string line;
    std::getline(file, line);
    data_start = std::stoll(line);
    check(data_start >= 16 && data_start <= 1048576, "invalid SPHERE header size");
    std::map<std::string, std::string> fields;
    bool ended = false;
    while (std::getline(file, line) && file.tellg() <= data_start) {
      if (line == "end_head") { ended = true; break; }
      std::istringstream input(line); std::string key, kind, value;
      if (input >> key >> kind >> value) fields[key] = value;
    }
    check(ended, "unterminated SPHERE header");
    metadata.sample_rate = std::stoll(fields.at("sample_rate"));
    metadata.channels = std::stoll(fields.at("channel_count"));
    metadata.frames = std::stoll(fields.at("sample_count"));
    check(metadata.sample_rate > 0 && metadata.channels > 0 && metadata.channels <= 256 && metadata.frames >= 0,
          "invalid SPHERE audio dimensions");
    check(fields.at("sample_n_bytes") == "2" && (!fields.count("sample_coding") || fields.at("sample_coding") == "pcm"),
          "SPHERE reader supports 16-bit PCM (TEDLIUM); compressed SPHERE is unavailable");
    const auto order = fields.count("sample_byte_format") ? fields.at("sample_byte_format") : "01";
    check(order == "01" || order == "10", "invalid SPHERE byte order");
    big_endian = order == "10";
    metadata.bits = 16; metadata.encoding = "PCM_S";
    file.seekg(0, std::ios::end);
    const auto size = static_cast<int64_t>(file.tellg());
    check(size >= data_start && metadata.frames <= (size - data_start) / (2 * metadata.channels), "truncated SPHERE audio");
    seek(0);
  }
  void seek(int64_t frame) override {
    check(frame >= 0, "frame offset must be nonnegative");
    position = std::min(frame, metadata.frames);
    file.clear(); file.seekg(data_start + position * metadata.channels * 2);
  }
  at::Tensor read(int64_t frames, bool normalize, bool channels_first) override {
    check(frames >= -1, "num_frames must be -1 or nonnegative");
    const auto count = frames < 0 ? metadata.frames - position : std::min(frames, metadata.frames - position);
    auto output = at::empty({count, metadata.channels}, normalize ? at::kFloat : at::kShort);
    std::vector<uint8_t> bytes(65536);
    const auto samples = count * metadata.channels;
    for (int64_t start = 0; start < samples; start += bytes.size() / 2) {
      const auto n = std::min<int64_t>(bytes.size() / 2, samples - start);
      read_exact(file, bytes.data(), n * 2);
      for (int64_t i = 0; i < n; ++i) {
        const auto *p = bytes.data() + i * 2;
        const auto value = std::bit_cast<int16_t>(big_endian ? uint16_t(uint16_t(p[0]) << 8 | p[1]) : u16(p));
        if (normalize) output.data_ptr<float>()[start + i] = value * (1.0f / 32768.0f);
        else output.data_ptr<int16_t>()[start + i] = value;
      }
    }
    position += count;
    return channels_first ? output.transpose(0, 1) : output;
  }
};
class WavReader final : public Reader {
  std::ifstream file;
  uint64_t data_start = 0, data_bytes = 0;
  int64_t position = 0;
  uint16_t tag = 0, block = 0;
public:
  explicit WavReader(const std::string &path) : file(path, std::ios::binary) {
    if (!file) throw std::runtime_error("cannot open audio file: " + path);
    file.seekg(0, std::ios::end);
    auto file_size = file.tellg();
    file.seekg(0);
    uint8_t head[12]; read_exact(file, head, 12);
    check(!std::memcmp(head, "RIFF", 4) && !std::memcmp(head + 8, "WAVE", 4), "not a little-endian RIFF WAV");
    const uint64_t riff_end = uint64_t(u32(head + 4)) + 8;
    check(riff_end >= 12 && riff_end <= uint64_t(file_size), "truncated RIFF payload");
    bool format = false, data = false;
    while (uint64_t(file.tellg()) + 8 <= riff_end) {
      uint8_t chunk[8]; read_exact(file, chunk, 8);
      auto length = u32(chunk + 4);
      auto start = uint64_t(file.tellg());
      check(start + length <= riff_end, "WAV chunk exceeds RIFF payload");
      if (!std::memcmp(chunk, "fmt ", 4)) {
        check(length >= 16, "short WAV fmt chunk");
        uint8_t fmt[40]{}; read_exact(file, fmt, std::min<uint32_t>(length, 40));
        tag = u16(fmt); metadata.channels = u16(fmt + 2); metadata.sample_rate = u32(fmt + 4);
        block = u16(fmt + 12); metadata.bits = u16(fmt + 14);
        if (tag == 0xfffe) {
          check(length >= 40 && u16(fmt + 16) >= 22 && u16(fmt + 18) == metadata.bits,
                "unsupported WAV extensible format or valid bits");
          const uint8_t suffix[14] = {0,0,0,0,0x10,0,0x80,0,0,0xaa,0,0x38,0x9b,0x71};
          check(!std::memcmp(fmt + 26, suffix, 14), "unsupported WAV subformat GUID");
          tag = u16(fmt + 24);
        }
        check(metadata.channels > 0 && metadata.channels <= 256 && metadata.sample_rate > 0,
              "invalid WAV channels or sample rate");
        check((tag == 1 && (metadata.bits == 8 || metadata.bits == 16 || metadata.bits == 24 || metadata.bits == 32)) ||
              (tag == 3 && (metadata.bits == 32 || metadata.bits == 64)), "unsupported WAV sample format");
        check(block == metadata.channels * (metadata.bits / 8), "invalid WAV block alignment");
        metadata.encoding = tag == 3 ? "PCM_F" : metadata.bits == 8 ? "PCM_U" : "PCM_S";
        format = true;
      } else if (!std::memcmp(chunk, "data", 4) && !data) {
        data_start = start; data_bytes = length; data = true;
      }
      file.seekg(static_cast<std::streamoff>(start + length + (length & 1)));
    }
    check(format && data && data_bytes % block == 0, "WAV requires valid fmt and whole data frames");
    metadata.frames = data_bytes / block;
    seek(0);
  }
  void seek(int64_t frame) override {
    check(frame >= 0, "frame offset must be nonnegative");
    position = std::min(frame, metadata.frames);
    file.clear(); file.seekg(static_cast<std::streamoff>(data_start + position * block));
  }
  at::Tensor read(int64_t frames, bool normalize, bool channels_first) override {
    check(frames >= -1, "num_frames must be -1 or nonnegative");
    const int64_t count = frames < 0 ? metadata.frames - position : std::min(frames, metadata.frames - position);
    auto type = at::kFloat;
    if (!normalize && tag == 1) type = metadata.bits == 8 ? at::kByte : metadata.bits == 16 ? at::kShort : at::kInt;
    auto output = at::empty({count, metadata.channels}, at::TensorOptions().dtype(type));
    const int64_t samples = count * metadata.channels;
    // Native 16/32-bit PCM with normalize=false can go straight into Tensor storage.
    if (std::endian::native == std::endian::little &&
        ((!normalize && tag == 1 && metadata.bits != 24) || (tag == 3 && metadata.bits == 32))) {
      read_exact(file, output.data_ptr(), count * block);
    } else {
      constexpr int64_t chunk_samples = 32768;
      std::vector<uint8_t> bytes(static_cast<size_t>(chunk_samples * (metadata.bits / 8)));
      for (int64_t start = 0; start < samples; start += chunk_samples) {
        auto n = std::min(chunk_samples, samples - start);
        read_exact(file, bytes.data(), n * (metadata.bits / 8));
        // Hoist format selection out of the hot loop. These loops vectorize;
        // scalar per-sample format dispatch would inhibit SIMD conversion.
        if (type == at::kFloat && tag == 1 && metadata.bits == 16) {
          auto *destination = output.data_ptr<float>() + start;
          for (int64_t i = 0; i < n; ++i)
            destination[i] = std::bit_cast<int16_t>(u16(bytes.data() + 2 * i)) * (1.0f / 32768.0f);
          continue;
        }
        if (type == at::kFloat && tag == 1 && metadata.bits == 32) {
          auto *destination = output.data_ptr<float>() + start;
          for (int64_t i = 0; i < n; ++i)
            destination[i] = std::bit_cast<int32_t>(u32(bytes.data() + 4 * i)) * (1.0f / 2147483648.0f);
          continue;
        }
        if (tag == 1 && metadata.bits == 24) {
          if (type == at::kFloat) {
            auto *destination = output.data_ptr<float>() + start;
            for (int64_t i = 0; i < n; ++i) {
              const auto *p = bytes.data() + 3 * i;
              const auto value = std::bit_cast<int32_t>(uint32_t(p[0]) << 8 |
                uint32_t(p[1]) << 16 | uint32_t(p[2]) << 24);
              destination[i] = value * (1.0f / 2147483648.0f);
            }
          } else {
            auto *destination = output.data_ptr<int32_t>() + start;
            for (int64_t i = 0; i < n; ++i) {
              const auto *p = bytes.data() + 3 * i;
              destination[i] = std::bit_cast<int32_t>(uint32_t(p[0]) << 8 |
                uint32_t(p[1]) << 16 | uint32_t(p[2]) << 24);
            }
          }
          continue;
        }
        for (int64_t i = 0; i < n; ++i) {
          const auto *p = bytes.data() + i * (metadata.bits / 8);
          double value;
          int32_t integer = 0;
          if (tag == 3) {
            if (metadata.bits == 32) value = std::bit_cast<float>(u32(p));
            else { uint64_t bits = u32(p) | uint64_t(u32(p + 4)) << 32; value = std::bit_cast<double>(bits); }
          } else {
            if (metadata.bits == 8) integer = int32_t(*p) - 128;
            else if (metadata.bits == 16) integer = std::bit_cast<int16_t>(u16(p));
            else if (metadata.bits == 24) integer = std::bit_cast<int32_t>(uint32_t(p[0]) << 8 | uint32_t(p[1]) << 16 | uint32_t(p[2]) << 24);
            else integer = std::bit_cast<int32_t>(u32(p));
            value = integer / (metadata.bits == 8 ? 128.0 : metadata.bits == 16 ? 32768.0 : 2147483648.0);
          }
          if (type == at::kFloat) output.data_ptr<float>()[start + i] = static_cast<float>(value);
          else output.data_ptr<int32_t>()[start + i] = integer;
        }
      }
    }
    position += count;
    return channels_first ? output.transpose(0, 1) : output;
  }
};
#ifdef __APPLE__
void os_check(OSStatus status, const char *operation) {
  if (status) throw std::runtime_error(std::string(operation) + " (CoreAudio status " + std::to_string(status) + ")");
}
class AppleReader final : public Reader {
  ExtAudioFileRef file = nullptr;
  bool mp3 = false;
  int64_t position = 0, leading_trim = 0;

  // Xing/Info stores encoder delay and padding even when CoreAudio omits its
  // packet table (notably mono MP3). Read only the bounded first-frame header.
  void mp3_gapless(const std::string &path) {
    AudioFileID audio_file; UInt32 size = sizeof(audio_file);
    if (ExtAudioFileGetProperty(file, kExtAudioFileProperty_AudioFile, &size, &audio_file)) return;
    AudioFilePacketTableInfo table{}; size = sizeof(table);
    if (!AudioFileGetProperty(audio_file, kAudioFilePropertyPacketTableInfo, &size, &table)) return;
    std::ifstream input(path, std::ios::binary);
    uint8_t id3[10]{}; input.read(reinterpret_cast<char *>(id3), sizeof(id3));
    uint64_t offset = 0;
    if (input.gcount() == 10 && !std::memcmp(id3, "ID3", 3)) {
      for (int i = 6; i < 10; ++i) { if (id3[i] & 128) return; offset = offset * 128 + id3[i]; }
      offset += 10 + ((id3[5] & 16) ? 10 : 0);
    }
    input.clear(); input.seekg(static_cast<std::streamoff>(offset));
    uint8_t bytes[256]{}; input.read(reinterpret_cast<char *>(bytes), sizeof(bytes));
    const auto length = static_cast<size_t>(input.gcount());
    if (length < 8 || bytes[0] != 255 || (bytes[1] & 0xe0) != 0xe0) return;
    const auto version = (bytes[1] >> 3) & 3;
    if (version == 1 || ((bytes[1] >> 1) & 3) != 1) return;
    const bool mono = (bytes[3] >> 6) == 3;
    size_t index = 4 + ((bytes[1] & 1) ? 0 : 2) + (version == 3 ? (mono ? 17 : 32) : (mono ? 9 : 17));
    if (index + 12 > length || (std::memcmp(bytes + index, "Xing", 4) && std::memcmp(bytes + index, "Info", 4))) return;
    auto be32 = [&](size_t i) { return uint32_t(bytes[i]) << 24 | uint32_t(bytes[i+1]) << 16 | uint32_t(bytes[i+2]) << 8 | bytes[i+3]; };
    const auto flags = be32(index + 4); index += 8;
    if (!(flags & 1)) return;
    const int64_t frames = be32(index); index += 4;
    if (flags & 2) index += 4;
    if (flags & 4) index += 100;
    if (flags & 8) index += 4;
    if (index + 24 > length || (std::memcmp(bytes + index, "LAME", 4) &&
        std::memcmp(bytes + index, "Lavf", 4) && std::memcmp(bytes + index, "Lavc", 4))) return;
    const auto delay = int64_t(bytes[index+21]) * 16 + (bytes[index+22] >> 4);
    const auto padding = int64_t(bytes[index+22] & 15) * 256 + bytes[index+23];
    const auto total = frames * (version == 3 ? 1152 : 576);
    if (total <= delay + padding || total > metadata.frames) return;
    leading_trim = delay;
    metadata.frames = total - delay - padding;
  }

  UInt32 read_into(float *destination, UInt32 count) {
    AudioBufferList buffers{1, {{static_cast<UInt32>(metadata.channels),
      static_cast<UInt32>(count * metadata.channels * 4), destination}}};
    os_check(ExtAudioFileRead(file, &count, &buffers), "decode audio");
    return count;
  }
public:
  explicit AppleReader(const std::string &path) {
    auto url = CFURLCreateFromFileSystemRepresentation(nullptr, reinterpret_cast<const UInt8 *>(path.data()), path.size(), false);
    check(url != nullptr, "invalid audio path");
    auto status = ExtAudioFileOpenURL(url, &file); CFRelease(url);
    os_check(status, "open audio");
    try {
      AudioStreamBasicDescription source{}; UInt32 size = sizeof(source);
      os_check(ExtAudioFileGetProperty(file, kExtAudioFileProperty_FileDataFormat, &size, &source), "audio format");
      metadata.sample_rate = static_cast<int64_t>(source.mSampleRate); metadata.channels = source.mChannelsPerFrame;
      metadata.bits = source.mBitsPerChannel;
      switch (source.mFormatID) {
      case kAudioFormatLinearPCM:
        metadata.encoding = source.mFormatFlags & kAudioFormatFlagIsFloat ? "PCM_F" :
          source.mFormatFlags & kAudioFormatFlagIsSignedInteger ? "PCM_S" : "PCM_U";
        break;
      case kAudioFormatMPEG4AAC: metadata.encoding = "AAC"; break;
      case kAudioFormatMPEGLayer3: metadata.encoding = "MP3"; break;
      case kAudioFormatFLAC: metadata.encoding = "FLAC"; break;
      case kAudioFormatAppleLossless: metadata.encoding = "ALAC"; break;
      default: metadata.encoding = "UNKNOWN";
      }
      SInt64 length = 0; size = sizeof(length);
      os_check(ExtAudioFileGetProperty(file, kExtAudioFileProperty_FileLengthFrames, &size, &length), "audio length");
      metadata.frames = length;
      AudioStreamBasicDescription client{};
      client.mSampleRate = source.mSampleRate; client.mFormatID = kAudioFormatLinearPCM;
      client.mFormatFlags = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked | kAudioFormatFlagsNativeEndian;
      client.mBytesPerPacket = client.mBytesPerFrame = 4 * source.mChannelsPerFrame;
      client.mFramesPerPacket = 1; client.mChannelsPerFrame = source.mChannelsPerFrame; client.mBitsPerChannel = 32;
      check(metadata.channels > 0 && metadata.channels <= 256 && metadata.sample_rate > 0, "invalid audio format");
      os_check(ExtAudioFileSetProperty(file, kExtAudioFileProperty_ClientDataFormat, sizeof(client), &client), "decoder output format");
      mp3 = source.mFormatID == kAudioFormatMPEGLayer3;
      if (mp3) { mp3_gapless(path); seek(0); }
    } catch (...) { ExtAudioFileDispose(file); file = nullptr; throw; }
  }
  ~AppleReader() override { if (file) ExtAudioFileDispose(file); }
  void seek(int64_t frame) override {
    check(frame >= 0, "frame offset must be nonnegative");
    frame = std::min(frame, metadata.frames);
    if (mp3) {
      // MP3 seeks are packet-granular in CoreAudio. Decode/discard the prefix
      // to retain the sample-index contract; memory remains bounded.
      os_check(ExtAudioFileSeek(file, 0), "seek audio");
      int64_t remaining = frame + leading_trim;
      std::vector<float> scratch(32768 * metadata.channels);
      while (remaining > 0) {
        auto count = read_into(scratch.data(), static_cast<UInt32>(std::min<int64_t>(remaining, 32768)));
        if (!count) break;
        remaining -= count;
      }
    } else os_check(ExtAudioFileSeek(file, frame), "seek audio");
    position = frame;
  }
  at::Tensor read(int64_t frames, bool, bool channels_first) override {
    check(frames >= -1, "num_frames must be -1 or nonnegative");
    const auto count = frames < 0 ? std::max<int64_t>(0, metadata.frames - position) : std::min(frames, std::max<int64_t>(0, metadata.frames - position));
    auto output = at::empty({count, metadata.channels}, at::kFloat);
    int64_t done = 0;
    while (done < count) {
      UInt32 n = static_cast<UInt32>(std::min<int64_t>(count - done, 32768));
      n = read_into(output.data_ptr<float>() + done * metadata.channels, n);
      if (!n) break;
      done += n;
    }
    output = output.narrow(0, 0, done);
    position += done;
    return channels_first ? output.transpose(0, 1) : output;
  }
};
#endif
}
std::unique_ptr<Reader> open(const std::string &path, const std::string &backend) {
  check(path.find('\0') == std::string::npos, "audio path contains NUL");
  check(backend == "auto" || backend == "wav" || backend == "coreaudio", "unknown audio backend");
  std::ifstream probe(path, std::ios::binary); char head[12]{}; probe.read(head, 12);
  if (backend == "auto" && !std::memcmp(head, "NIST_1A\n", 8)) return std::make_unique<SphereReader>(path);
  if (backend == "wav" || (backend == "auto" && !std::memcmp(head, "RIFF", 4) && !std::memcmp(head + 8, "WAVE", 4)))
    return std::make_unique<WavReader>(path);
#ifdef __APPLE__
  return std::make_unique<AppleReader>(path);
#else
  throw std::runtime_error("compressed audio requires the CoreAudio backend on macOS; portable backend supports PCM WAV");
#endif
}
void save_wav(const std::string &path, const at::Tensor &waveform, int64_t rate,
              bool channels_first, const std::string &encoding, int64_t bits) {
  check(waveform.dim() == 2, "save expects a 2D audio tensor");
  check(rate > 0 && rate <= 768000, "invalid sample rate");
  auto samples = (channels_first ? waveform.transpose(0, 1) : waveform).detach().cpu().contiguous();
  const auto channels = samples.size(1), frames = samples.size(0);
  check(channels > 0 && channels <= 256, "invalid channel count");
  const bool floating = encoding == "PCM_F" || (encoding == "auto" && samples.is_floating_point());
  if (bits == 0) bits = floating ? 32 : samples.scalar_type() == at::kByte ? 8 : samples.scalar_type() == at::kShort ? 16 : 32;
  check(encoding == "auto" || encoding == "PCM_F" || encoding == "PCM_S" || encoding == "PCM_U", "unsupported WAV encoding");
  check(floating ? (bits == 32 || bits == 64) : (bits == 8 || bits == 16 || bits == 24 || bits == 32), "unsupported WAV bit depth");
  check(encoding != "PCM_U" || bits == 8, "PCM_U requires 8 bits");
  check(encoding != "PCM_S" || bits != 8, "8-bit WAV requires PCM_U");
  const uint64_t bytes = uint64_t(frames) * channels * (bits / 8);
  check(bytes <= UINT32_MAX - 36 - (bytes & 1), "WAV exceeds RIFF size limit");
  check(path.find('\0') == std::string::npos, "audio path contains NUL");
  std::ofstream file(path, std::ios::binary); if (!file) throw std::runtime_error("cannot write WAV: " + path);
  auto put16 = [&](uint16_t v) { char p[2] = {char(v), char(v >> 8)}; file.write(p, 2); };
  auto put32 = [&](uint32_t v) { put16(v); put16(v >> 16); };
  file.write("RIFF", 4); put32(36 + bytes + (bytes & 1)); file.write("WAVEfmt ", 8); put32(16);
  put16(floating ? 3 : 1); put16(channels); put32(rate); put32(rate * channels * (bits / 8)); put16(channels * (bits / 8)); put16(bits);
  file.write("data", 4); put32(bytes);
  auto values = samples.to(at::kDouble); const auto *p = values.data_ptr<double>();
  std::vector<char> buffer; buffer.reserve(65536);
  for (int64_t i = 0; i < samples.numel(); ++i) {
    uint64_t value;
    if (floating) value = bits == 32 ? std::bit_cast<uint32_t>(static_cast<float>(p[i])) : std::bit_cast<uint64_t>(p[i]);
    else {
      check(std::isfinite(p[i]), "integer PCM cannot encode non-finite samples");
      double scaled = samples.is_floating_point() ? p[i] * std::ldexp(1.0, bits - 1) : p[i];
      if (bits == 8 && samples.is_floating_point()) scaled += 128;
      if (bits == 24 && !samples.is_floating_point()) scaled /= 256;
      const double low = bits == 8 ? 0 : -std::ldexp(1.0, bits - 1);
      const double high = bits == 8 ? 255 : std::ldexp(1.0, bits - 1) - 1;
      value = static_cast<uint64_t>(static_cast<int64_t>(std::clamp(std::nearbyint(scaled), low, high)));
    }
    for (int j = 0; j < bits / 8; ++j) buffer.push_back(static_cast<char>(value >> (8 * j)));
    if (buffer.size() >= 65536) { file.write(buffer.data(), buffer.size()); buffer.clear(); }
  }
  file.write(buffer.data(), buffer.size()); if (bytes & 1) file.put(0);
  if (!file) throw std::runtime_error("failed to write WAV");
}
}
