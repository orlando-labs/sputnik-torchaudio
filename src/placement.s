package torchaudio.placement

from torch.autograd.context import execution_mode
from torch.device import device_text

export place_module!

native def _place!(core, device as Str, dtype as Str, parameter as Bool, mode as Int) from "sta_model_place" blocking

def place_module!(module, device, dtype):
  mode = execution_mode()
  module.named_parameters.each |name, parameter|:
    target = if device == null then parameter._core.device else device_text(device)
    _place!(parameter._core, target, dtype.to_str, true, mode)
  module.named_buffers.each |name, buffer|:
    target = if device == null then buffer._core.device else device_text(device)
    _place!(buffer._core, target, dtype.to_str, false, mode)
  module
