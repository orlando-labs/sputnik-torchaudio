package torchaudio.transforms.pitch_shift

from torchaudio.arguments import bind
from torchaudio.transforms.module import AudioModule
from torchaudio.functional import hann_window
from torchaudio.pitch import pitch_shift

export PitchShift

class PitchShift < AudioModule:
  attr window

  def init(*args, **kwargs):
    (sample_rate, n_steps, bins_per_octave, n_fft, win_length, hop_length, window_fn, wkwargs) = bind(args, kwargs,
      ["sample_rate", "n_steps", "bins_per_octave", "n_fft", "win_length", "hop_length",
        "window_fn", "wkwargs"],
      {"bins_per_octave": 12, "n_fft": 512, "win_length": null, "hop_length": null, "window_fn":
        null, "wkwargs": null})
    _initialize_registry!
    @sample_rate = sample_rate
    @n_steps = n_steps
    @bins_per_octave = bins_per_octave
    @n_fft = n_fft
    @win_length = if win_length == null then n_fft else win_length
    @hop_length = if hop_length == null then @win_length // 4 else hop_length
    options = if wkwargs == null then {} else wkwargs
    @window = if (&window_fn) == null then hann_window(@win_length, **options) else window_fn(@win_length, **options)
    register_buffer!("window", @window)

  def forward(waveform):
    pitch_shift(waveform, @sample_rate, @n_steps, bins_per_octave: @bins_per_octave,
      n_fft: @n_fft, win_length: @win_length, hop_length: @hop_length, window: @window)

  def _place!(device, dtype):
    @window = @window.to(device:, dtype:)
    @buffers["window"] = @window
