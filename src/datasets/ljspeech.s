package torchaudio.datasets.ljspeech

from torchaudio.datasets.common import directory?, file?

from torchaudio.datasets.base import AudioDataset
from torchaudio.datasets.common import path, table, waveform, require_directory!
from torchaudio.datasets.archive import download!, extract!
from torchaudio.arguments import bind

export LJSPEECH

class LJSPEECH < AudioDataset:
  def init(*args, **kwargs):
    (root, url, folder_in_archive, download) = bind(args, kwargs,
      ["root", "url", "folder_in_archive", "download"],
      {"url": "https://data.keithito.com/data/speech/LJSpeech-1.1.tar.bz2", "folder_in_archive": "wavs", "download": false})
    @root = root.to_str
    base = fs.Path(url).basename.split(".tar.bz2")[0]
    @path = path(root, base, folder_in_archive)
    if download and not directory?(@path):
      archive = path(root, fs.Path(url).basename)
      download!(url, archive, checksum: "be1a30453f28eb8dd26af4101ae40cbf2c50413b1bb21936cbcdc6fae3de8aa5")
      extract!(archive, root)
    require_directory!(@path)
    @items = table(path(root, base, "metadata.csv"), delimiter: "|", quoting: false)

  def [](index):
    row = @items[index]
    (audio, rate) = waveform(path(@path, row[0] + ".wav"))
    (audio, rate, row[1], row[2])
