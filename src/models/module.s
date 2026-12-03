package torchaudio.models.module

from torch.nn.module import Module
from torch.autograd.context import execution_mode
from torchaudio.placement import place_module!
from torchaudio.state_dict import load_state!
from torchaudio.state_dict import state_dict as export_state, snapshot_state_dict as snapshot_state

export AudioModel, uniform_parameter!, initialized_linear, invoke
from torch.nn.linear import Linear

native def _uniform!(core, bound, mode as Int) from "sta_model_uniform"

def uniform_parameter!(parameter, bound):
  _uniform!(parameter._core, bound, execution_mode())
  parameter

def initialized_linear(input, output):
  layer = Linear(input, output)
  uniform_parameter!(layer.weight, 1.0 / Math.sqrt(input))
  uniform_parameter!(layer.bias, 1.0 / Math.sqrt(input))
  layer

def invoke(module, x, mutate): if mutate then module.call!(x) else module(x)

class AudioModel < Module:
  def state_dict(keep_vars: false): export_state(self, keep_vars)

  def snapshot_state_dict(): snapshot_state(self)

  def load_state_dict!(state, strict: true):
    load_state!(self, state, strict)

  def to!(device: null, dtype: "same"): place_module!(self, device, dtype)
