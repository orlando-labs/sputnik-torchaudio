#include "audio.h"
#include <algorithm>
#include <chrono>
#include <iostream>
#include <vector>
using Clock = std::chrono::steady_clock;
int main(int argc, char **argv) {
  try {
    if (argc < 2) throw std::invalid_argument("audio_bench requires audio paths");
    for (int i = 1; i < argc; ++i) {
      auto metadata = sputnik_audio::open(argv[i])->metadata;
      double checksum = 0;
      std::vector<double> times;
      for (int run = 0; run < 12; ++run) {
        auto start = Clock::now();
        auto samples = sputnik_audio::open(argv[i])->read(-1, true, true);
        auto elapsed = std::chrono::duration<double>(Clock::now() - start).count();
        checksum = samples.square().sum().item<double>();
        if (run >= 3) times.push_back(elapsed);
      }
      std::sort(times.begin(), times.end());
      auto median = times[times.size() / 2];
      std::cout << argv[i] << ": median_ms=" << median * 1000
        << ", audio_seconds_per_second=" << (double(metadata.frames) / metadata.sample_rate) / median
        << ", checksum=" << checksum << '\n';
    }
  } catch (const std::exception &error) { std::cerr << error.what() << '\n'; return 1; }
}
