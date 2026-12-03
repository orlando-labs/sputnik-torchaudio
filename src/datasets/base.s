package torchaudio.datasets.base

from torch.data.dataset import Dataset

export AudioDataset

class AudioDataset < Dataset:
  attr root

  def count(): @items.count

  def each(&block):
    count.times |index|: block(self[index])
    self

  def metadata(): Array.of(count) |index|: get_metadata(index)
