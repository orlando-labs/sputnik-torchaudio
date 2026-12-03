package torchaudio.datasets.iemocap

from torchaudio.datasets.base import AudioDataset
from torchaudio.datasets.common import path, files, lines, stem, waveform, require_directory!
from torchaudio.arguments import bind

export IEMOCAP

class IEMOCAP < AudioDataset:
  attr data from @items
  attr mapping

  def init(*args, **kwargs):
    (root, sessions, utterance_type) = bind(args, kwargs, ["root", "sessions", "utterance_type"], {"sessions": [1, 2, 3, 4, 5], "utterance_type": null})
    @root = root.to_str
    @path = path(root, "IEMOCAP")
    require_directory!(@path)
    raise ValueError("unsupported IEMOCAP utterance_type") unless utterance_type in [null, "scripted", "improvised"]
    @items = []
    @mapping = {}
    all = {}
    sessions.each |session|:
      prefix = "Session#{session}"
      audio_files = files(path(@path, prefix, "sentences", "wav"), depth: 2, suffix: ".wav")
      audio_files.each |file|:
        all[stem(file)] = true
      labels = files(path(@path, prefix, "dialog", "EmoEvaluation"), suffix: ".txt")
      labels.each |file|:
        next if utterance_type == "scripted" and not file.contains?("script")
        next if utterance_type == "improvised" and not file.contains?("impro")
        lines(file).each |line|:
          next unless line.starts_with?("[")
          fields = line.split("\t")
          next unless all.has_key?(fields[1]) and fields[2] in ["neu", "hap", "ang", "sad", "exc", "fru"]
          @mapping[fields[1]] = {"label": fields[2]}
      audio_files.each |file|:
        id = stem(file)
        if @mapping.has_key?(id):
          @items.push!(id)
          @mapping[id]["path"] = file[(@path.length + 1)...file.length]

  def get_metadata(index):
    id = @items[index]
    (@mapping[id]["path"], 16000, id, @mapping[id]["label"], id.split("_")[0])

  def [](index):
    row = get_metadata(index)
    (audio, rate) = waveform(path(@path, row[0]), rate: row[1])
    [audio, rate, *row[2...row.count]].tuple
