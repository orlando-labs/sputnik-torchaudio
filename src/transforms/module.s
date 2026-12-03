package torchaudio.transforms.module

from torch.nn.module import Module
from torchaudio.placement import place_module!
from torchaudio.state_dict import load_state!
from torchaudio.state_dict import state_dict as export_state, snapshot_state_dict as snapshot_state

export AudioModule

class AudioModule < Module:
  def state_dict(keep_vars: false): export_state(self, keep_vars)

  def snapshot_state_dict(): snapshot_state(self)

  def to!(device: null, dtype: "same"): place_module!(self, device, dtype)

  def load_state_dict!(state, strict: true): load_state!(self, state, strict)

  def _place!(device, dtype): self
