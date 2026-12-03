package torchaudio.state_dict

from torchaudio.state_dict_result import StateDictResult
from torch.tensor.value import Tensor
from torch.autograd.context import execution_mode

export load_state!, state_dict, snapshot_state_dict

native def _copy!(target, source, mode as Int) from "sta_model_load" blocking

def state_dict(module, keep_vars):
  module.named_parameters.merge(module.named_buffers).transformed_values |value|:
    if keep_vars then value else value.detach

def snapshot_state_dict(module):
  state_dict(module, false).transformed_values: $it.copy.snapshot

def load_state!(module, state, strict):
  raise TypeError("state dict must be a Map") unless Map === state
  named = module.named_parameters.merge(module.named_buffers)
  missing = []
  unexpected = state.keys.select |name|: not named.has_key?(name)
  errors = []
  mode = execution_mode()
  named.each |name, target|:
    source = null
    if state.has_key?(name):
      source = state[name]
    elif name.ends_with?(".num_batches_tracked"):
      # Without version metadata, upstream BatchNorm supplies its current
      # counter when an old checkpoint omits num_batches_tracked.
      source = target
    else:
      missing.push!(name)
      next
    if not (Tensor === source):
      errors.push!("#{name}: state value must be a Tensor")
      next
    source = source[0] if target.rank == 0 and source.shape == [1]
    if target.shape != source.shape:
      errors.push!("#{name}: shape mismatch")
      next
    _copy!(target._core, source._core, mode)
  if strict:
    errors.push!("missing keys: #{missing}") unless missing.empty?
    errors.push!("unexpected keys: #{unexpected}") unless unexpected.empty?
  raise ValueError("state dict load failed: #{errors}") unless errors.empty?
  StateDictResult(missing, unexpected)
