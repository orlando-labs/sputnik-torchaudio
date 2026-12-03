package torchaudio.datasets.quesst14

from torchaudio.datasets.common import directory?, file?

from torchaudio.datasets.base import AudioDataset
from torchaudio.datasets.common import path, lines, stem, words, waveform, require_directory!
from torchaudio.datasets.archive import download!, extract!
from torchaudio.arguments import bind

export QUESST14

class QUESST14 < AudioDataset:
  attr data from @items

  def init(*args, **kwargs):
    (root, subset, language, download) = bind(args, kwargs, ["root", "subset", "language", "download"], {"language": "nnenglish", "download": false})
    raise ValueError("unsupported QUESST14 subset") unless subset in ["docs", "dev", "eval"]
    raise ValueError("unsupported QUESST14 language") unless language in [null, "albanian", "basque", "czech", "nnenglish", "romanian", "slovak"]
    @root = root.to_str
    @path = path(root, "quesst14Database")
    archive = path(root, "quesst14Database.tgz")
    unless directory?(@path):
      require_directory!(@path) unless download or file?(archive)
      download!("https://speech.fit.vutbr.cz/files/quesst14Database.tgz", archive, checksum: "4f869e06bc066bbe9c5dde31dbd3909a0870d70291110ebbb38878dcbc2fc5e4") unless file?(archive)
      extract!(archive, root)
    listing = {"docs": "language_key_utterances.lst", "dev": "language_key_dev.lst", "eval": "language_key_eval.lst"}[subset]
    @items = []
    lines(path(@path, "scoring", listing)).each |line|:
      next if line.strip == ""
      row = words(line)
      next if language != null and row[1] != language
      slash = row[0].index("/")
      @items.push!(if slash == null then row[0] else row[0][(slash + 1)...row[0].length])

  def get_metadata(index): (@items[index], 8000, stem(@items[index]))

  def [](index):
    row = get_metadata(index)
    (audio, rate) = waveform(path(@path, row[0]), rate: row[1])
    (audio, rate, row[2])
