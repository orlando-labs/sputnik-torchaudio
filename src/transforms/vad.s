package torchaudio.transforms.vad

from torchaudio.arguments import bind
from torchaudio.transforms.module import AudioModule
from torchaudio.vad import vad

export Vad

class Vad < AudioModule:
  def init(*args, **kwargs):
    (sample_rate, trigger_level, trigger_time, search_time, allowed_gap, pre_trigger_time, boot_time, noise_up_time, noise_down_time, noise_reduction_amount, measure_freq, measure_duration, measure_smooth_time, hp_filter_freq, lp_filter_freq, hp_lifter_freq, lp_lifter_freq) = bind(args, kwargs,
      ["sample_rate", "trigger_level", "trigger_time", "search_time", "allowed_gap",
        "pre_trigger_time", "boot_time", "noise_up_time", "noise_down_time",
        "noise_reduction_amount", "measure_freq", "measure_duration", "measure_smooth_time",
        "hp_filter_freq", "lp_filter_freq", "hp_lifter_freq", "lp_lifter_freq"],
      {"trigger_level": 7.0, "trigger_time": 0.25, "search_time": 1.0, "allowed_gap": 0.25,
        "pre_trigger_time": 0.0, "boot_time": 0.35, "noise_up_time": 0.1, "noise_down_time": 0.01,
        "noise_reduction_amount": 1.35, "measure_freq": 20.0, "measure_duration": null,
        "measure_smooth_time": 0.4, "hp_filter_freq": 50.0, "lp_filter_freq": 6000.0,
        "hp_lifter_freq": 150.0, "lp_lifter_freq": 2000.0})
    _initialize_registry!
    @sample_rate = sample_rate
    @options = {trigger_level:, trigger_time:, search_time:, allowed_gap:, pre_trigger_time:,
      boot_time:, noise_up_time:, noise_down_time:, noise_reduction_amount:, measure_freq:,
      measure_duration:, measure_smooth_time:, hp_filter_freq:, lp_filter_freq:,
      hp_lifter_freq:, lp_lifter_freq:}

  def forward(waveform): vad(waveform, @sample_rate, **@options)
