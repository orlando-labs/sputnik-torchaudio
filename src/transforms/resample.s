package torchaudio.transforms.resample

from torchaudio.arguments import bind
from torchaudio.transforms.module import AudioModule
from torchaudio.core import positive_rate!
from torchaudio.functional import sinc_kernel, apply_sinc

export Resample

class Resample < AudioModule:
  attr orig_freq
  attr new_freq

  def init(*args, **kwargs):
    (orig_freq, new_freq, resampling_method, lowpass_filter_width, rolloff, beta, dtype) = bind(args, kwargs,
      ["orig_freq", "new_freq", "resampling_method", "lowpass_filter_width", "rolloff", "beta",
        "dtype"],
      {"orig_freq": 16000, "new_freq": 16000, "resampling_method": "sinc_interp_hann",
        "lowpass_filter_width": 6, "rolloff": 0.99, "beta": null, "dtype": null}, positional_limit:
        6)
    _initialize_registry!
    positive_rate!(orig_freq)
    positive_rate!(new_freq)
    @orig_freq = orig_freq
    @new_freq = new_freq
    if orig_freq != new_freq:
      parameters = sinc_kernel(orig_freq, new_freq,
        lowpass_filter_width:, rolloff:, resampling_method:, beta:,
        dtype: if dtype == null then "float64" else dtype.to_str)
      @width = parameters[1]
      @source = parameters[2]
      @target = parameters[3]
      @kernel = parameters[0].to(device: "cpu", dtype: if dtype == null then "float32" else dtype.to_str)
      register_buffer!("kernel", @kernel)

  def forward(waveform):
    return waveform if @orig_freq == @new_freq
    apply_sinc(waveform, @kernel, @width, @source, @target)

  def _place!(device, dtype):
    if @orig_freq != @new_freq:
      @kernel = @kernel.to(device:, dtype:)
      @buffers["kernel"] = @kernel
