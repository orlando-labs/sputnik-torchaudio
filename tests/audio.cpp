#include "audio.h"
#include <ATen/ATen.h>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

using namespace sputnik_audio;
void check(bool value, const char *message) { if (!value) throw std::runtime_error(message); }
void near(const at::Tensor &a, const at::Tensor &b, double tolerance, const char *message) {
  check(a.sizes() == b.sizes(), message);
  check((a.to(at::kDouble) - b.to(at::kDouble)).abs().max().item<double>() <= tolerance, message);
}
int main(int argc, char **argv) {
  try {
    std::filesystem::create_directories("build/fixtures");
    const auto t = at::arange(16003, at::kFloat);
    const auto wave = at::stack({(t * 0.1).sin() * 0.75, (t * 0.17).cos() * 0.5});
    for (int bits : {8, 16, 24, 32}) {
      const auto path = "build/fixtures/pcm" + std::to_string(bits) + ".wav";
      save_wav(path, wave, 16000, true, bits == 8 ? "PCM_U" : "PCM_S", bits);
      auto reader = open(path);
      check(reader->metadata.frames == 16003 && reader->metadata.channels == 2, "metadata");
      near(reader->read(-1, true, true), wave, std::ldexp(1.0, 1 - bits), "integer WAV quantization");
      reader->seek(31);
      near(reader->read(105, true, false), wave.narrow(1, 31, 105).transpose(0, 1), std::ldexp(1.0, 1 - bits), "range + layout");
      reader->seek(16000);
      check(reader->read(20, false, true).size(1) == 3, "short tail");
      check(reader->read(20, true, true).size(1) == 0, "EOF");
      reader->seek(999999);
      check(reader->read(-1, true, true).size(1) == 0, "seek past EOF");
      bool failed = false;
      try { reader->seek(-1); } catch (const std::invalid_argument &) { failed = true; }
      check(failed, "negative offset");
      reader->seek(0);
      auto raw = reader->read(4, false, true);
      check(raw.scalar_type() == (bits == 8 ? at::kByte : bits == 16 ? at::kShort : at::kInt), "raw integer dtype");
      save_wav("build/fixtures/raw.wav", raw, 16000, true, bits == 8 ? "PCM_U" : "PCM_S", bits);
      near(open("build/fixtures/raw.wav")->read(-1, false, true), raw, 0, "integer bit exact round trip");
    }
    // Signed packed PCM24: extrema, sign extension and a conversion-chunk tail.
    const auto codes24 = at::tensor({INT32_MIN, -256, 0, 256, INT32_MAX - 255}, at::kInt)
      .repeat({8002}).narrow(0, 0, 40006).reshape({2, 20003});
    save_wav("build/fixtures/edges24.wav", codes24, 16000, true, "PCM_S", 24);
    near(open("build/fixtures/edges24.wav")->read(-1, false, true), codes24, 0, "PCM24 signed exact across chunks");
    near(open("build/fixtures/edges24.wav")->read(-1, true, true), codes24.to(at::kFloat) / 2147483648.0,
      0, "PCM24 normalized exact across chunks");
    for (int bits : {32, 64}) {
      save_wav("build/fixtures/float.wav", wave, 16000, true, "PCM_F", bits);
      near(open("build/fixtures/float.wav")->read(-1, false, true), wave, 0, "float decode always float32");
    }
    save_wav("build/fixtures/odd.wav", wave.narrow(0, 0, 1).narrow(1, 0, 3), 16000, true, "PCM_U", 8);
    check(open("build/fixtures/odd.wav")->metadata.frames == 3, "odd RIFF padding");
    save_wav("build/fixtures/empty.wav", at::empty({2, 0}), 16000, true, "PCM_F", 32);
    check(open("build/fixtures/empty.wav")->read(-1, true, true).sizes() == at::IntArrayRef({2, 0}), "empty file");
    { std::ofstream out("build/fixtures/broken.wav", std::ios::binary); out.write("RIFF\xff\xff\xff\xffWAVE", 12); }
    bool failed = false;
    try { open("build/fixtures/broken.wav"); } catch (const std::exception &) { failed = true; }
    check(failed, "truncated RIFF must fail");
#ifdef __APPLE__
    auto direct = open("build/fixtures/pcm16.wav")->read(-1, true, true);
    near(open("build/fixtures/pcm16.wav", "coreaudio")->read(-1, true, true), direct, 0, "independent CoreAudio PCM oracle");
#endif
    // tools/test supplies generated compressed fixtures after the first run.
    for (int i = 1; i < argc; ++i) {
      auto reader = open(argv[i]);
      auto full = reader->read(-1, true, true);
      check(full.size(0) == reader->metadata.channels && full.size(1) > 15000 &&
            full.size(1) == reader->metadata.frames, "compressed decode metadata and gapless length");
      // AAC perceptual-noise synthesis is not PCM-bit-exact after seeking.
      // Keep a bounded full-scale error for these generated tone fixtures;
      // lossless and MP3 same-decoder seeks retain the strict PCM check.
      const auto tolerance = reader->metadata.encoding == "AAC" ? 0.005 : 2e-5;
      reader->seek(137);
      near(reader->read(103, true, true), full.narrow(1, 137, 103), tolerance, "compressed sample-accurate seek");
      reader->seek(full.size(1) - 103);
      near(reader->read(103, true, true), full.narrow(1, full.size(1) - 103, 103), tolerance, "compressed near-EOF seek");
      reader->seek(137);
      near(reader->read(103, true, true), full.narrow(1, 137, 103), tolerance, "repeated compressed seek");
      std::cout << "PASS compressed " << argv[i] << '\n';
    }
    std::cout << "PASS audio native: PCM8/16/24/32, float32/64, range, dtype, EOF, validation\n";
    return 0;
  } catch (const std::exception &error) { std::cerr << error.what() << '\n'; return 1; }
}
