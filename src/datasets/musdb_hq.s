package torchaudio.datasets.musdb_hq

from torchaudio.datasets.common import directory?, file?

from torchaudio.datasets.base import AudioDataset
from torchaudio.datasets.common import path, children, waveform, require_directory!
from torchaudio.datasets.archive import download!, extract!
from torchaudio.datasets.catalog_data import musdb_validation
from torchaudio.arguments import bind
from torch.nn.functional import stack

export MUSDB_HQ

def song_directories(root, relative: ""):
  output = []
  children(root).sorted.each |entry|:
    next unless directory?(entry)
    name = fs.Path(entry).basename
    next if name.starts_with?(".")
    nested = children(entry).select: directory?($it)
    if nested.empty?:
      output.push!(if relative == "" then name else path(relative, name))
    else:
      output += song_directories(entry, relative: if relative == "" then name else path(relative, name))
  output

class MUSDB_HQ < AudioDataset:
  attr sources
  attr split
  attr names from @items

  def init(*args, **kwargs):
    (root, subset, sources, split, download) = bind(args, kwargs, ["root", "subset", "sources", "split", "download"], {"sources": null, "split": null, "download": false})
    raise ValueError("unsupported MUSDB subset") unless subset in ["train", "test"]
    raise ValueError("unsupported MUSDB split") unless split in [null, "train", "validation"]
    @root = root.to_str
    @sources = if sources == null or sources.empty? then ["bass", "drums", "other", "vocals"] else sources
    @split = split
    base = path(root, "musdb18hq")
    @path = path(base, subset)
    unless directory?(@path):
      archive = path(root, "musdb18hq.zip")
      require_directory!(@path) unless download or file?(archive)
      download!("https://zenodo.org/record/3338373/files/musdb18hq.zip", archive, checksum: "baac80d0483c61d74b2e5f3be75fa557eec52898339e6aa45c1fa48833c5d21d") unless file?(archive)
      extract!(archive, base)
    validation = musdb_validation()
    @items = if split == "validation":
      validation
    else:
      song_directories(@path).select |name|: split == null or not validation.include?(name)
    @items = @items.sorted unless split == "validation"

  def [](index):
    name = @items[index]
    frames = null
    tracks = @sources.map |source|:
      (audio, rate) = waveform(path(@path, name, source + ".wav"), rate: 44100)
      raise ValueError("source frame counts differ") if frames != null and frames != audio.shape[-1]
      frames = audio.shape[-1]
      audio
    (stack(tracks), 44100, frames, name)
