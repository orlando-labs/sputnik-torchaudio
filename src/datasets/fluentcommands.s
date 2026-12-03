package torchaudio.datasets.fluentcommands

from torchaudio.datasets.base import AudioDataset
from torchaudio.datasets.common import path, table, stem, waveform, require_directory!
from torchaudio.arguments import bind

export FluentSpeechCommands

class FluentSpeechCommands < AudioDataset:
  attr header
  attr data

  def init(*args, **kwargs):
    (root, subset) = bind(args, kwargs, ["root", "subset"], {"subset": "train"})
    raise ValueError("subset must be train, valid or test") unless subset in ["train", "valid", "test"]
    @root = root.to_str
    @path = path(root, "fluent_speech_commands_dataset")
    require_directory!(@path)
    rows = table(path(@path, "data", "#{subset}_data.csv"))
    @header = rows[0]
    @data = rows[1...rows.count]
    @items = @data

  def get_metadata(index):
    row = @items[index]
    column = @header.find_index: $it == "path"
    filename = stem(row[column])
    (path("wavs", "speakers", row[2], filename + ".wav"), 16000, filename, row[2], row[3], row[4], row[5], row[6])

  def [](index):
    row = get_metadata(index)
    (audio, rate) = waveform(path(@path, row[0]), rate: row[1])
    [audio, rate, *row[2...row.count]].tuple
