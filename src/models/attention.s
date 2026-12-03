package torchaudio.models.attention

from torchaudio.models.module import AudioModel, initialized_linear, uniform_parameter!
from torch.tensor.factories import zeros
from torch.tensor.value import Tensor
from torch.nn.functional import linear
from torch.autograd.context import execution_mode, no_grad

export AudioAttention

native def _attention(q, k, v, mask, probability, mode as Int) from "sta_model_attention" blocking

class AudioAttention < AudioModel:
  attr in_proj_weight
  attr in_proj_bias
  attr out_proj

  def init(dimension, heads, dropout: 0.0):
    _initialize_registry!
    raise ValueError("heads must divide dimension") unless heads > 0 and dimension % heads == 0
    @dimension = dimension
    @heads = heads
    @dropout = dropout
    @in_proj_weight = zeros([dimension * 3, dimension], requires_grad: true)
    @in_proj_bias = zeros([dimension * 3], requires_grad: true)
    register_parameter!("in_proj_weight", @in_proj_weight)
    register_parameter!("in_proj_bias", @in_proj_bias)
    @out_proj = initialized_linear(dimension, dimension)
    uniform_parameter!(@in_proj_weight, Math.sqrt(1.5 / dimension))
    no_grad: @out_proj.bias.zero!

  def stateful?(): training? and @dropout > 0 and @dropout < 1

  def _process(input, padding, mutate):
    raise ValueError("attention dropout consumes RNG; use call! or eval!") if stateful? and not mutate
    x = input.transpose(0, 1)
    projection = linear(x, @in_proj_weight, bias: @in_proj_bias)
    shape = [x.shape[0], x.shape[1], @heads, @dimension // @heads]
    q = projection.narrow(-1, 0, @dimension).reshape(shape).transpose(1, 2)
    k = projection.narrow(-1, @dimension, @dimension).reshape(shape).transpose(1, 2)
    v = projection.narrow(-1, @dimension * 2, @dimension).reshape(shape).transpose(1, 2)
    mask = if padding == null then null else padding.eq(false).unsqueeze(1).unsqueeze(1)._core
    probability = if training? then @dropout else 0.0
    output = Tensor(_attention(q._core, k._core, v._core, mask, probability, execution_mode()))
    # Upstream MHA returns contiguous [time, batch, dimension]. Dropout uses
    # physical iteration order, so a transposed view changes seeded masks.
    @out_proj(output.transpose(1, 2).reshape(x.shape)).transpose(0, 1).contiguous

  def forward(input, padding): _process(input, padding, false)

  def forward!(input, padding): _process(input, padding, true)
