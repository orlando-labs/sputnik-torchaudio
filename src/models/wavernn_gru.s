package torchaudio.models.wavernn_gru

from torchaudio.models.module import AudioModel, uniform_parameter!
from torchaudio.arguments import bind
from torch.tensor.factories import zeros
from torch.tensor.value import Tensor
from torch.autograd.context import execution_mode

export WaveGRU

native def _gru(input, hidden, weights, training as Bool, mode as Int) from "sta_model_gru" blocking

class WaveGRU < AudioModel:
  attr input_size
  attr hidden_size
  attr num_layers
  attr batch_first
  attr bidirectional
  attr weight_ih_l0
  attr weight_hh_l0
  attr bias_ih_l0
  attr bias_hh_l0

  def init(input_size, hidden_size):
    _initialize_registry!
    @input_size = input_size
    @hidden_size = hidden_size
    @num_layers = 1
    @batch_first = true
    @bidirectional = false
    @weight_ih_l0 = zeros([hidden_size * 3, input_size], requires_grad: true)
    @weight_hh_l0 = zeros([hidden_size * 3, hidden_size], requires_grad: true)
    @bias_ih_l0 = zeros([hidden_size * 3], requires_grad: true)
    @bias_hh_l0 = zeros([hidden_size * 3], requires_grad: true)
    register_parameter!("weight_ih_l0", @weight_ih_l0)
    register_parameter!("weight_hh_l0", @weight_hh_l0)
    register_parameter!("bias_ih_l0", @bias_ih_l0)
    register_parameter!("bias_hh_l0", @bias_hh_l0)
    parameters.each |parameter|: uniform_parameter!(parameter, 1.0 / Math.sqrt(hidden_size))

  def forward(*args, **kwargs):
    (input, hx) = bind(args, kwargs, ["input", "hx"], {"hx": null})
    raise ValueError("GRU expects rank 2 or 3 input") unless input.rank in [2, 3]
    unbatched = input.rank == 2
    x = if unbatched then input.unsqueeze(0) else input
    hidden = if hx == null:
      zeros([1, x.shape[0], @hidden_size], dtype: x._core.dtype, device: x._core.device)
    elif unbatched:
      hx.unsqueeze(1)
    else:
      hx
    weights = [@weight_ih_l0._core, @weight_hh_l0._core, @bias_ih_l0._core, @bias_hh_l0._core]
    result = _gru(x._core, hidden._core, weights, training?, execution_mode())
    output = Tensor(result[0])
    state = Tensor(result[1])
    if unbatched then (output.squeeze(dim: 0), state.squeeze(dim: 1)) else (output, state)
