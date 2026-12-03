package torchaudio.datasets.commonvoice

from torchaudio.datasets.base import AudioDataset
from torchaudio.datasets.common import path, table, waveform
from torchaudio.arguments import bind

export COMMONVOICE

class COMMONVOICE < AudioDataset:
  def init(*args, **kwargs):
    (root, tsv) = bind(args, kwargs, ["root", "tsv"], {"tsv": "train.tsv"})
    @root = root.to_str
    rows = table(path(root, tsv), delimiter: "\t")
    @header = rows[0]
    @items = rows[1...rows.count]

  def [](index):
    raise ValueError("expected second CommonVoice column to be path") unless @header[1] == "path"
    row = @items[index]
    filename = row[1]
    filename += ".mp3" unless filename.ends_with?(".mp3")
    (audio, rate) = waveform(path(@root, "clips", filename))
    metadata = {}
    Math.min(@header.count, row.count).times |column|:
      metadata[@header[column]] = row[column]
    (audio, rate, metadata)
