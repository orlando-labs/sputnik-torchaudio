package torchaudio.transforms.rnnt_loss

from torchaudio.arguments import bind
from torchaudio.transforms.module import AudioModule
from torchaudio.sequence import rnnt_loss

export RNNTLoss

class RNNTLoss < AudioModule:
  def init(*args, **kwargs):
    (blank, clamp, reduction, fused_log_softmax) = bind(args, kwargs,
      ["blank", "clamp", "reduction", "fused_log_softmax"],
      {"blank": -1, "clamp": -1.0, "reduction": "mean", "fused_log_softmax": true})
    _initialize_registry!
    @blank = blank
    @clamp = clamp
    @reduction = reduction
    @fused = fused_log_softmax

  def forward(logits, targets, logit_lengths, target_lengths):
    rnnt_loss(logits, targets, logit_lengths, target_lengths, blank: @blank, clamp: @clamp,
      reduction: @reduction, fused_log_softmax: @fused)
