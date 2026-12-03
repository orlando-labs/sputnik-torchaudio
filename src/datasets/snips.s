package torchaudio.datasets.snips

from torchaudio.datasets.base import AudioDataset
from torchaudio.datasets.common import path, files, lines, stem, words, waveform, require_directory!
from torchaudio.arguments import bind

export Snips

class Snips < AudioDataset:
  attr data from @items
  attr labels
  attr audio_path

  def init(*args, **kwargs):
    (root, subset, speakers, audio_format) = bind(args, kwargs, ["root", "subset", "speakers", "audio_format"], {"speakers": null, "audio_format": "mp3"})
    raise ValueError("unsupported Snips subset") unless subset in ["train", "valid", "test"]
    raise ValueError("audio_format must be mp3 or wav") unless audio_format in ["mp3", "wav"]
    speakers = ["Aditi", "Amy", "Brian", "Emma", "Geraint", "Ivy", "Joanna", "Joey", "Justin", "Kendra", "Kimberly", "Matthew", "Nicole", "Raveena", "Russell", "Salli"] if speakers == null
    @root = root.to_str
    @path = path(root, "SNIPS")
    @audio_path = path(@path, subset)
    require_directory!(@path)
    @items = files(@audio_path, suffix: ".#{audio_format}").select |file|: speakers.include?(fs.Path(file).basename.split("-")[0])
    @labels = {}
    lines(path(@path, "all.iob.snips.txt")).each |line|:
      next if line.strip == ""
      space = line.index(" ")
      id = line[0...space]
      next unless id.contains?(subset)
      fields = line[(space + 1)...line.length].strip.split("\t")
      transcript = fields[0].split(" ")
      tagged = fields[1].split(" ")
      @labels[id] = (transcript[1...(transcript.count - 1)].join(" "), tagged[1...(tagged.count - 1)].join(" "), tagged[-1])

  def get_metadata(index):
    file = @items[index]
    id = stem(file)
    [file[(@path.length + 1)...file.length], 16000, id, *@labels[id]].tuple

  def [](index):
    row = get_metadata(index)
    (audio, rate) = waveform(path(@path, row[0]), rate: row[1])
    [audio, rate, *row[2...row.count]].tuple
