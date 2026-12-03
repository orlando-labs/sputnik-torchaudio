package torchaudio.datasets.librimix

from torchaudio.datasets.base import AudioDataset
from torchaudio.datasets.common import path, waveform, require_directory!
from torchaudio.datasets.common import files as list_files
from torchaudio.arguments import bind

export LibriMix

class LibriMix < AudioDataset:
  attr sample_rate
  attr task
  attr mix_dir
  attr src_dirs
  attr files from @items

  def init(*args, **kwargs):
    (root, subset, num_speakers, sample_rate, task, mode) = bind(args, kwargs,
      ["root", "subset", "num_speakers", "sample_rate", "task", "mode"],
      {"subset": "train-360", "num_speakers": 2, "sample_rate": 8000, "task": "sep_clean", "mode": "min"})
    @root = path(root, "Libri#{num_speakers}Mix")
    require_directory!(@root)
    raise ValueError("mode must be min or max") unless mode in ["min", "max"]
    raise ValueError("sample_rate must be 8000 or 16000") unless sample_rate in [8000, 16000]
    mixes = {"sep_clean": "mix_clean", "enh_single": "mix_single", "enh_both": "mix_both", "sep_noisy": "mix_both"}
    raise ValueError("unsupported LibriMix task") unless mixes.has_key?(task)
    @sample_rate = sample_rate
    @task = task
    prefix = path("wav#{sample_rate // 1000}k", mode, subset)
    @mix_dir = path(@root, prefix, mixes[task])
    @mixed = path(prefix, mixes[task])
    @sources = if task == "enh_both" then [path(prefix, "mix_clean")] else Array.of(num_speakers) |i|: path(prefix, "s#{i + 1}")
    @src_dirs = @sources.map |entry|: path(@root, entry)
    @items = list_files(@mix_dir, suffix: ".wav").map: fs.Path($it).basename

  def get_metadata(index):
    file = @items[index]
    (@sample_rate, path(@mixed, file), @sources.map |entry|: path(entry, file))

  def [](index):
    row = get_metadata(index)
    mixed = waveform(path(@root, row[1]), rate: @sample_rate)[0]
    sources = row[2].map |file|:
      source = waveform(path(@root, file), rate: @sample_rate)[0]
      raise ValueError("mixed and source waveform shapes differ") unless source.shape == mixed.shape
      source
    (@sample_rate, mixed, sources)
