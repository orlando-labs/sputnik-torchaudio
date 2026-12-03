package torchaudio.datasets.gtzan

from torchaudio.datasets.common import directory?, file?

from torchaudio.datasets.base import AudioDataset
from torchaudio.datasets.common import path, children, stem, waveform, require_directory!
from torchaudio.datasets.archive import download!, extract!
from torchaudio.datasets.catalog_data import gtzan_data
from torchaudio.arguments import bind

export GTZAN

class GTZAN < AudioDataset:
  attr url
  attr folder_in_archive
  attr download
  attr subset

  def init(*args, **kwargs):
    (root, url, folder_in_archive, download, subset) = bind(args, kwargs,
      ["root", "url", "folder_in_archive", "download", "subset"],
      {"url": "http://opihi.cs.uvic.ca/sound/genres.tar.gz", "folder_in_archive": "genres", "download": false, "subset": null})
    raise ValueError("unsupported GTZAN subset") unless subset in [null, "training", "validation", "testing"]
    @root = root.to_str
    @url = url
    @folder_in_archive = folder_in_archive
    @download = download
    @subset = subset
    @path = path(root, folder_in_archive)
    config = gtzan_data()
    if download and not directory?(@path):
      archive = path(root, fs.Path(url).basename)
      download!(url, archive, checksum: config["checksums"][url])
      extract!(archive, root)
    require_directory!(@path)
    @items = []
    if subset != null:
      @items = config[subset]
    else:
      config["genres"].each |genre|:
        children(path(@path, genre)).sorted.each |file|:
          next unless fs.Path(file).extname.downcase == ".wav"
          id = stem(file)
          parts = id.split(".")
          next unless parts.count == 2 and config["genres"].include?(parts[0]) and parts[1].length == 5
          valid = parts[1].chars.all? |char|: "0123456789".contains?(char)
          @items.push!(id) if valid

  def [](index):
    id = @items[index]
    label = id.split(".")[0]
    (audio, rate) = waveform(path(@path, label, id + ".wav"))
    (audio, rate, label)
