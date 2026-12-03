package torchaudio.datasets.librilight_limited

from torchaudio.datasets.common import directory?, file?

from torchaudio.datasets.base import AudioDataset
from torchaudio.datasets.common import path, files, stem, lines, waveform, require_directory!
from torchaudio.datasets.archive import download!, extract!
from torchaudio.arguments import bind

export LibriLightLimited

class LibriLightLimited < AudioDataset:
  def init(*args, **kwargs):
    (root, subset, download) = bind(args, kwargs, ["root", "subset", "download"], {"subset": "10min", "download": false})
    raise ValueError("unsupported LibriLight subset") unless subset in ["10min", "1h", "10h"]
    @root = root.to_str
    @path = path(root, "librispeech_finetuning")
    unless directory?(@path):
      require_directory!(@path) unless download
      archive = path(root, "librispeech_finetuning.tgz")
      download!("https://dl.fbaipublicfiles.com/librilight/data/librispeech_finetuning.tgz", archive, checksum: "5d1efdc777b548194d7e09ba89126e2188026df9fd57aa57eb14408d2b2342af")
      extract!(archive, root)
    @items = files(path(@path, "1h"), depth: 5, suffix: ".flac").select |file|:
      subset != "10min" or file.starts_with?(path(@path, "1h", "0") + "/")
    @items += files(path(@path, "9h"), depth: 4, suffix: ".flac") if subset == "10h"
    @items = @items.sorted

  def [](index):
    file = @items[index]
    id = stem(file)
    fields = id.split("-")
    transcript = null
    lines(path(fs.Path(file).parent, "#{fields[0]}-#{fields[1]}.trans.txt")).each |line|:
      next unless line.starts_with?(id + " ")
      transcript = line[(id.length + 1)...line.length].strip
    raise IOError("transcript not found for #{id}") if transcript == null
    audio = waveform(file)[0]
    (audio, 16000, transcript, fields[0].int, fields[1].int, fields[2].int)
