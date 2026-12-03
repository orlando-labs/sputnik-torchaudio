package torchaudio.sequence

from torch.tensor.value import Tensor
from torch.autograd.context import execution_mode

export rnnt_loss, forced_align

native def _sequence(op as Str, inputs, options, mode as Int) from "sta_audio_sequence" blocking

def rnnt_loss(logits, targets, logit_lengths, target_lengths, blank: -1, clamp: -1,
    reduction: "mean", fused_log_softmax: true):
  Tensor(_sequence("rnnt", [logits._core, targets._core, logit_lengths._core, target_lengths._core],
    [blank, clamp, reduction, fused_log_softmax], execution_mode()))

def forced_align(log_probs, targets, input_lengths: null, target_lengths: null, blank: 0):
  il = if input_lengths == null then null else input_lengths._core
  tl = if target_lengths == null then null else target_lengths._core
  result = _sequence("forced_align", [log_probs._core, targets._core, il, tl], [blank], execution_mode())
  (Tensor(result[0]), Tensor(result[1]))
