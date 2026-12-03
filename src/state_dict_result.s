package torchaudio.state_dict_result

export StateDictResult

class StateDictResult:
  attr missing_keys
  attr unexpected_keys

  def init(@missing_keys, @unexpected_keys)

  def [](index): [@missing_keys, @unexpected_keys][index]

  def to_a(): [@missing_keys, @unexpected_keys]

  def count(): 2
