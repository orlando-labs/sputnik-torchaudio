package torchaudio.models.fully_connected

from torchaudio.arguments import bind
from torchaudio.models.module import AudioModel, uniform_parameter!
from torchaudio.models.dropout import AudioDropout
from torch.nn.linear import Linear
from torch.nn.functional import hardtanh

export FullyConnected

class FullyConnected < AudioModel:
  attr fc
  attr relu_max_clip
  attr dropout

  def init(*args, **kwargs):
    (n_feature, n_hidden, dropout, relu_max_clip) = bind(args, kwargs,
      ["n_feature", "n_hidden", "dropout", "relu_max_clip"],
      {"relu_max_clip": 20})
    _initialize_registry!
    @fc = Linear(n_feature, n_hidden)
    bound = 1.0 / Math.sqrt(n_feature)
    uniform_parameter!(@fc.weight, bound)
    uniform_parameter!(@fc.bias, bound)
    @relu_max_clip = relu_max_clip
    @dropout = dropout
    @dropout_layer = AudioDropout(dropout)

  def forward(x): @dropout_layer(hardtanh(@fc(x).relu, min_value: 0, max_value: @relu_max_clip))

  def forward!(x): @dropout_layer.call!(hardtanh(@fc(x).relu, min_value: 0, max_value: @relu_max_clip))
