package torchaudio.models.deepspeech

from torchaudio.arguments import bind
from torchaudio.models.module import AudioModel, uniform_parameter!
from torchaudio.models.fully_connected import FullyConnected
from torch.nn.linear import Linear
from torch.nn.rnn import RNN
from torchaudio.models.recurrent_parameters import recurrent_parameters

export DeepSpeech, FullyConnected

class DeepSpeech < AudioModel:
  attr fc1
  attr fc2
  attr fc3
  attr bi_rnn
  attr fc4
  attr out
  attr n_hidden

  def init(*args, **kwargs):
    (n_feature, n_hidden, n_class, dropout) = bind(args, kwargs,
      ["n_feature", "n_hidden", "n_class", "dropout"],
      {"n_hidden": 2048, "n_class": 40, "dropout": 0.0})
    _initialize_registry!
    @n_hidden = n_hidden
    @fc1 = FullyConnected(n_feature, n_hidden, dropout)
    @fc2 = FullyConnected(n_hidden, n_hidden, dropout)
    @fc3 = FullyConnected(n_hidden, n_hidden, dropout)
    @bi_rnn = RNN(n_hidden, n_hidden, nonlinearity: "relu", bidirectional: true, batch_first: false)
    @bi_rnn.cells.each |cell|:
      [cell.input_projection.weight, cell.hidden_projection.weight,
        cell.input_projection.bias, cell.hidden_projection.bias].each |parameter|:
        uniform_parameter!(parameter, 1.0 / Math.sqrt(n_hidden))
    @fc4 = FullyConnected(n_hidden, n_hidden, dropout)
    @out = Linear(n_hidden, n_class)
    uniform_parameter!(@out.weight, 1.0 / Math.sqrt(n_hidden))
    uniform_parameter!(@out.bias, 1.0 / Math.sqrt(n_hidden))
    register_module!("fc1", @fc1)
    register_module!("fc2", @fc2)
    register_module!("fc3", @fc3)
    register_module!("bi_rnn", @bi_rnn)
    register_module!("fc4", @fc4)
    register_module!("out", @out)

  def named_parameters():
    result = {}
    recurrent_added = false
    super().each |name, parameter|:
      if name.starts_with?("bi_rnn.cells."):
        unless recurrent_added:
          recurrent_parameters(@bi_rnn, "bi_rnn").each |key, value|:
            result[key] = value
          recurrent_added = true
      else:
        result[name] = parameter
    result

  def _process(x, mutate):
    x = if mutate then @fc3.call!(@fc2.call!(@fc1.call!(x))) else @fc3(@fc2(@fc1(x)))
    (x, hidden) = @bi_rnn(x.squeeze(dim: 1).transpose(0, 1))
    x = x.narrow(-1, 0, @n_hidden) + x.narrow(-1, @n_hidden, @n_hidden)
    x = if mutate then @fc4.call!(x) else @fc4(x)
    @out(x).transpose(0, 1).log_softmax(dim: 2)

  def forward(x): _process(x, false)

  def forward!(x): _process(x, true)
