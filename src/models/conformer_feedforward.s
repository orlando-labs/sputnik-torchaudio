package torchaudio.models.conformer_feedforward

from torchaudio.models.module import AudioModel, initialized_linear, invoke
from torchaudio.models.dropout import AudioDropout
from torch.nn.layer_norm import LayerNorm
from torch.nn.silu import SiLU
from torch.nn.sequential import Sequential

export FeedForwardModule

class FeedForwardModule < AudioModel:
  attr sequential

  def init(input_dim, hidden_dim, dropout: 0.0):
    _initialize_registry!
    @sequential = Sequential([LayerNorm(input_dim), initialized_linear(input_dim, hidden_dim),
      SiLU(), AudioDropout(dropout), initialized_linear(hidden_dim, input_dim), AudioDropout(dropout)])

  def forward(x): @sequential(x)

  def forward!(x): @sequential.call!(x)
