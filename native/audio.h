#pragma once
#include <ATen/ATen.h>
#include <cstdint>
#include <memory>
#include <string>

namespace sputnik_audio {
struct Metadata {
  int64_t sample_rate = 0, frames = 0, channels = 0, bits = 0;
  std::string encoding;
};
class Reader {
public:
  Metadata metadata;
  virtual ~Reader() = default;
  virtual void seek(int64_t frame) = 0;
  virtual at::Tensor read(int64_t frames, bool normalize, bool channels_first) = 0;
};
std::unique_ptr<Reader> open(const std::string &path, const std::string &backend = "auto");
void save_wav(const std::string &path, const at::Tensor &waveform,
              int64_t sample_rate, bool channels_first, const std::string &encoding, int64_t bits);
}
