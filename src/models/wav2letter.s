package torchaudio.models.wav2letter

from torchaudio.arguments import bind
from torchaudio.models.module import AudioModel, uniform_parameter!
from torch.nn.conv1d import Conv1d
from torch.nn.relu import ReLU
from torch.nn.sequential import Sequential

export Wav2Letter

def _convolution(input, output, size, stride: 1, padding: 0):
  layer = Conv1d(input, output, size, stride:, padding:)
  bound = 1.0 / Math.sqrt(input * size)
  uniform_parameter!(layer.weight, bound)
  uniform_parameter!(layer.bias, bound)
  layer

class Wav2Letter < AudioModel:
  attr acoustic_model

  def init(*args, **kwargs):
    (num_classes, input_type, num_features) = bind(args, kwargs,
      ["num_classes", "input_type", "num_features"],
      {"num_classes": 40, "input_type": "waveform", "num_features": 1})
    _initialize_registry!
    width = if input_type == "waveform" then 250 else num_features
    layers = [_convolution(width, 250, 48, stride: 2, padding: 23), ReLU()]
    7.times:
      layers.push!(_convolution(250, 250, 7, padding: 3))
      layers.push!(ReLU())
    layers.push!(_convolution(250, 2000, 32, padding: 16))
    layers.push!(ReLU())
    layers.push!(_convolution(2000, 2000, 1))
    layers.push!(ReLU())
    layers.push!(_convolution(2000, num_classes, 1))
    layers.push!(ReLU())
    acoustic = Sequential(layers)
    @acoustic_model = null
    if input_type == "waveform":
      waveform = Sequential([_convolution(num_features, 250, 250, stride: 160, padding: 45), ReLU()])
      @acoustic_model = Sequential([waveform, acoustic])
    elif input_type in ["power_spectrum", "mfcc"]:
      @acoustic_model = acoustic

  def forward(x): @acoustic_model(x).log_softmax(dim: 1)
