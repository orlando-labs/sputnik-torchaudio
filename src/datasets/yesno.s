package torchaudio.datasets.yesno

from torchaudio.datasets.common import directory?, file?

from torchaudio.datasets.base import AudioDataset
from torchaudio.datasets.common import path, files, stem, waveform, require_directory!
from torchaudio.datasets.archive import download!, extract!
from torchaudio.arguments import bind

export YESNO

class YESNO < AudioDataset:
  def init(*args, **kwargs):
    (root, url, folder_in_archive, download) = bind(args, kwargs,
      ["root", "url", "folder_in_archive", "download"],
      {"url": "http://www.openslr.org/resources/1/waves_yesno.tar.gz", "folder_in_archive": "waves_yesno", "download": false})
    @root = root.to_str
    @path = path(root, folder_in_archive)
    if download and not directory?(@path):
      archive = path(root, fs.Path(url).basename)
      download!(url, archive, checksum: "c3f49e0cca421f96b75b41640749167b52118f232498667ca7a5f9416aef8e73")
      extract!(archive, root)
    require_directory!(@path)
    @items = files(@path, suffix: ".wav")

  def [](index):
    file = @items[index]
    (audio, rate) = waveform(file)
    (audio, rate, stem(file).split("_").map: $it.int)
