package torchaudio.datasets.libritts

from torchaudio.datasets.common import directory?, file?

from torchaudio.datasets.base import AudioDataset
from torchaudio.datasets.common import path, files, stem, first_line, waveform, require_directory!
from torchaudio.datasets.archive import download!, extract!
from torchaudio.arguments import bind

export LIBRITTS

class LIBRITTS < AudioDataset:
  def init(*args, **kwargs):
    (root, url, folder_in_archive, download) = bind(args, kwargs,
      ["root", "url", "folder_in_archive", "download"],
      {"url": "train-clean-100", "folder_in_archive": "LibriTTS", "download": false})
    checksums = {"dev-clean": "da0864e1bd26debed35da8a869dd5c04dfc27682921936de7cff9c8a254dbe1a",
      "dev-other": "d413eda26f3a152ac7c9cf3658ef85504dfb1b625296e5fa83727f5186cca79c",
      "test-clean": "234ea5b25859102a87024a4b9b86641f5b5aaaf1197335c95090cde04fe9a4f5",
      "test-other": "33a5342094f3bba7ccc2e0500b9e72d558f72eb99328ac8debe1d9080402f10d",
      "train-clean-100": "c5608bf1ef74bb621935382b8399c5cdd51cd3ee47cec51f00f885a64c6c7f6b",
      "train-clean-360": "ce7cff44dcac46009d18379f37ef36551123a1dc4e5c8e4eb73ae57260de4886",
      "train-other-500": "e35f7e34deeb2e2bdfe4403d88c8fdd5fbf64865cae41f027a185a6965f0a5df"}
    checksum = checksums[url]
    url = "http://www.openslr.org/resources/60/#{url}.tar.gz" if checksum != null
    @root = root.to_str
    base = fs.Path(url).basename.split(".")[0]
    @path = path(root, folder_in_archive, base)
    if download and not directory?(@path):
      archive = path(root, fs.Path(url).basename)
      download!(url, archive, checksum:)
      extract!(archive, root)
    require_directory!(@path)
    @items = files(@path, depth: 3, suffix: ".wav")

  def [](index):
    file = @items[index]
    id = stem(file)
    fields = id.split("_")
    original = first_line(path(fs.Path(file).parent, id + ".original.txt"))
    normalized = first_line(path(fs.Path(file).parent, id + ".normalized.txt"))
    (audio, rate) = waveform(file)
    (audio, rate, original, normalized, fields[0].int, fields[1].int, id)
