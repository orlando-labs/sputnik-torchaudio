package torchaudio.models.wavernn

from torchaudio.arguments import bind
from torchaudio.models.module import AudioModel, initialized_linear, uniform_parameter!
from torchaudio.models.wavernn_resblock import ResBlock
from torchaudio.models.wavernn_mel_resnet import MelResNet
from torchaudio.models.wavernn_stretch import Stretch2d
from torchaudio.models.wavernn_upsample import UpsampleNetwork
from torchaudio.models.wavernn_gru import WaveGRU
from torch.nn.relu import ReLU
from torch.nn.functional import cat, stack
from torch.tensor.factories import zeros
from torch.tensor.value import Tensor
from torch.autograd.context import execution_mode
from torchaudio.core import pad

export WaveRNN, ResBlock, MelResNet, Stretch2d, UpsampleNetwork

native def _sample(probability, mode as Int) from "sta_model_categorical"

class WaveRNN < AudioModel:
  attr kernel_size
  attr n_rnn
  attr n_aux
  attr hop_length
  attr n_classes
  attr n_bits
  attr upsample
  attr fc
  attr rnn1
  attr rnn2
  attr fc1
  attr fc2
  attr fc3
  attr relu1
  attr relu2

  def init(*args, **kwargs):
    (upsample_scales, n_classes, hop_length, n_res_block, n_rnn, n_fc, kernel_size, n_freq, n_hidden, n_output) = bind(args, kwargs,
      ["upsample_scales", "n_classes", "hop_length", "n_res_block", "n_rnn", "n_fc", "kernel_size", "n_freq", "n_hidden", "n_output"],
      {"n_res_block": 10, "n_rnn": 512, "n_fc": 512, "kernel_size": 5, "n_freq": 128, "n_hidden": 128, "n_output": 128})
    _initialize_registry!
    @kernel_size = kernel_size
    @pad = (if kernel_size % 2 == 0 then kernel_size else kernel_size - 1) // 2
    @n_rnn = n_rnn
    @n_aux = n_output // 4
    @hop_length = hop_length
    @n_classes = n_classes
    @n_bits = Math.floor(Math.log(n_classes) / Math.log(2)).int
    raise ValueError("upsample product must equal hop_length") unless upsample_scales.product == hop_length
    @upsample = UpsampleNetwork(upsample_scales, n_res_block:, n_freq:, n_hidden:, n_output:, kernel_size:)
    @fc = initialized_linear(n_freq + @n_aux + 1, n_rnn)
    @rnn1 = WaveGRU(n_rnn, n_rnn)
    @rnn2 = WaveGRU(n_rnn + @n_aux, n_rnn)
    @relu1 = ReLU()
    @relu2 = ReLU()
    @fc1 = initialized_linear(n_rnn + @n_aux, n_fc)
    @fc2 = initialized_linear(n_fc + @n_aux, n_fc)
    @fc3 = initialized_linear(n_fc, n_classes)
    register_module!("upsample", @upsample)
    register_module!("fc", @fc)
    register_module!("rnn1", @rnn1)
    register_module!("rnn2", @rnn2)
    register_module!("relu1", @relu1)
    register_module!("relu2", @relu2)
    register_module!("fc1", @fc1)
    register_module!("fc2", @fc2)
    register_module!("fc3", @fc3)

  def _process(waveform, specgram, mutate):
    raise ValueError("waveform channel must be 1") unless waveform.shape[1] == 1
    raise ValueError("spectrogram channel must be 1") unless specgram.shape[1] == 1
    waveform = waveform.squeeze(dim: 1)
    specgram = specgram.squeeze(dim: 1)
    (spectrogram, aux) = if mutate then @upsample.call!(specgram) else @upsample(specgram)
    spectrogram = spectrogram.transpose(1, 2)
    aux = aux.transpose(1, 2)
    parts = Array.of(4) |index|: aux.narrow(-1, index * @n_aux, @n_aux)
    x = @fc(cat([waveform.unsqueeze(-1), spectrogram, parts[0]], dim: -1))
    (first, hidden1) = @rnn1(x)
    residual = first + x
    (second, hidden2) = @rnn2(cat([residual, parts[1]], dim: -1))
    x = @fc1(cat([second + residual, parts[2]], dim: -1)).relu
    @fc3(@fc2(cat([x, parts[3]], dim: -1)).relu).unsqueeze(1)

  def forward(waveform, specgram): _process(waveform, specgram, false)

  def forward!(waveform, specgram): _process(waveform, specgram, true)

  def infer(*args, **kwargs):
    (specgram, lengths) = bind(args, kwargs, ["specgram", "lengths"], {"lengths": null})
    padded = pad(specgram, [@pad, @pad])
    (spectrogram, aux) = @upsample.call!(padded)
    output_lengths = if lengths == null then null else lengths * @upsample.total_scale
    batch = spectrogram.shape[0]
    options = {"device": specgram._core.device, "dtype": specgram._core.dtype}
    h1 = zeros([1, batch, @n_rnn], **options)
    h2 = zeros([1, batch, @n_rnn], **options)
    x = zeros([batch, 1], **options)
    parts = Array.of(4) |index|: aux.narrow(1, @n_aux * index, @n_aux)
    output = Array.of(spectrogram.shape[2]) |time|:
      values = parts.map |part|: part.select(-1, time)
      x = @fc(cat([x, spectrogram.select(-1, time), values[0]], dim: 1))
      first = @rnn1(x.unsqueeze(1), hx: h1)
      h1 = first[1]
      x = x + h1[0]
      second = @rnn2(cat([x, values[1]], dim: 1).unsqueeze(1), hx: h2)
      h2 = second[1]
      x = @fc1(cat([x + h2[0], values[2]], dim: 1)).relu
      logits = @fc3(@fc2(cat([x, values[3]], dim: 1)).relu)
      x = Tensor(_sample(logits.softmax(dim: 1)._core, execution_mode())).to(device: specgram._core.device, dtype: "float32")
      x = x * 2 / (2 ** @n_bits - 1.0) - 1.0
      x
    (stack(output).permute([1, 2, 0]), output_lengths)
