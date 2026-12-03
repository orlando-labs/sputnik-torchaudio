package torchaudio.datasets.cmuarctic

from torchaudio.datasets.common import directory?, file?

from torchaudio.datasets.base import AudioDataset
from torchaudio.datasets.common import path, lines, waveform, require_directory!
from torchaudio.datasets.archive import download!, extract!
from torchaudio.datasets.catalog_data import arctic_checksums
from torchaudio.arguments import bind

export CMUARCTIC

class CMUARCTIC < AudioDataset:
  def init(*args, **kwargs):
    (root, url, folder_in_archive, download) = bind(args, kwargs,
      ["root", "url", "folder_in_archive", "download"], {"url": "aew", "folder_in_archive": "ARCTIC", "download": false})
    url = "http://www.festvox.org/cmu_arctic/packed/cmu_us_#{url}_arctic.tar.bz2" if url in ["aew", "ahw", "aup", "awb", "axb", "bdl", "clb", "eey", "fem", "gka", "jmk", "ksp", "ljm", "lnh", "rms", "rxr", "slp", "slt"]
    @root = root.to_str
    base = path(root, folder_in_archive)
    fs.mkdir_p(base)
    @path = path(base, fs.Path(url).basename.split(".")[0])
    if download and not directory?(@path):
      archive = path(base, fs.Path(url).basename)
      download!(url, archive, checksum: arctic_checksums()[url])
      extract!(archive, base)
    require_directory!(@path)
    @items = lines(path(@path, "etc", "txt.done.data"))
    @items.pop! if @items[-1] == ""

  def [](index):
    line = @items[index].strip
    first = line.index(" ")
    rest = line[(first + 1)...line.length]
    split = rest.index(" ")
    id = rest[0...split]
    content = rest[(split + 1)...rest.length]
    transcript = content[1...(content.length - 3)]
    (audio, rate) = waveform(path(@path, "wav", id + ".wav"))
    (audio, rate, transcript, id.split("_")[1])
