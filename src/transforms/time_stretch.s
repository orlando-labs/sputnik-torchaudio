package torchaudio.transforms.time_stretch

from torchaudio.arguments import bind
from torchaudio.transforms.module import AudioModule
from torchaudio.extended import phase_vocoder
from torch.tensor.factories import linspace

export TimeStretch

class TimeStretch < AudioModule:
  attr phase_advance

  def init(*args, **kwargs):
    (hop_length, n_freq, fixed_rate) = bind(args, kwargs,
      ["hop_length", "n_freq", "fixed_rate"],
      {"hop_length": null, "n_freq": 201, "fixed_rate": null})
    _initialize_registry!
    hop = if hop_length == null then n_freq - 1 else hop_length
    @fixed_rate = fixed_rate
    @phase_advance = linspace(0, 3.141592653589793 * hop, steps: n_freq).unsqueeze(-1)
    register_buffer!("phase_advance", @phase_advance)

  def forward(complex_specgrams, overriding_rate: null):
    rate = if overriding_rate == null then @fixed_rate else overriding_rate
    raise ValueError("TimeStretch requires fixed_rate or overriding_rate") if rate == null
    phase_vocoder(complex_specgrams, rate, @phase_advance)

  def _place!(device, dtype):
    @phase_advance = @phase_advance.to(device:, dtype:)
    @buffers["phase_advance"] = @phase_advance
