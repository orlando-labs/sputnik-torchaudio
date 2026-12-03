package torchaudio.datasets.vctk

from torchaudio.datasets.common import directory?, file?

from torchaudio.datasets.base import AudioDataset
from torchaudio.datasets.common import path, children, files, stem, first_line, waveform, require_directory!
from torchaudio.datasets.archive import download!, extract!
from torchaudio.arguments import bind

export VCTK_092

class VCTK_092 < AudioDataset:
  def init(*args, **kwargs):
    (root, mic_id, download, url, audio_ext) = bind(args, kwargs,
      ["root", "mic_id", "download", "url", "audio_ext"],
      {"mic_id": "mic2", "download": false, "url": "https://datashare.is.ed.ac.uk/bitstream/handle/10283/3443/VCTK-Corpus-0.92.zip", "audio_ext": ".flac"})
    raise ValueError("mic_id must be mic1 or mic2") unless mic_id in ["mic1", "mic2"]
    @root = root.to_str
    @path = path(root, "VCTK-Corpus-0.92")
    @mic = mic_id
    @extension = audio_ext
    if download and not directory?(@path):
      archive = path(root, "VCTK-Corpus-0.92.zip")
      hash = if url == "https://datashare.is.ed.ac.uk/bitstream/handle/10283/3443/VCTK-Corpus-0.92.zip" then "f96258be9fdc2cbff6559541aae7ea4f59df3fcaf5cf963aae5ca647357e359c" else null
      download!(url, archive, checksum: hash)
      extract!(archive, @path)
    require_directory!(@path)
    @items = []
    children(path(@path, "txt")).sorted.each |speaker|:
      id = fs.Path(speaker).basename
      next if id == "p280" and mic_id == "mic2"
      files(speaker, suffix: ".txt").each |file|:
        sample = stem(file)
        audio = path(@path, "wav48_silence_trimmed", id, "#{sample}_#{mic_id}#{audio_ext}")
        next if id == "p362" and not file?(audio)
        @items.push!(sample.split("_"))

  def [](index):
    row = @items[index]
    id = "#{row[0]}_#{row[1]}"
    transcript = first_line(path(@path, "txt", row[0], id + ".txt"))
    (audio, rate) = waveform(path(@path, "wav48_silence_trimmed", row[0], "#{id}_#{@mic}#{@extension}"))
    (audio, rate, transcript, row[0], row[1])
