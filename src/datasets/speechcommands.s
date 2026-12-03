package torchaudio.datasets.speechcommands

from torchaudio.datasets.common import directory?, file?

from torchaudio.datasets.base import AudioDataset
from torchaudio.datasets.common import path, files, stem, lines, waveform, require_directory!
from torchaudio.datasets.archive import download!, extract!
from torchaudio.arguments import bind

export SPEECHCOMMANDS

class SPEECHCOMMANDS < AudioDataset:
  def init(*args, **kwargs):
    (root, url, folder_in_archive, download, subset) = bind(args, kwargs,
      ["root", "url", "folder_in_archive", "download", "subset"],
      {"url": "speech_commands_v0.02", "folder_in_archive": "SpeechCommands", "download": false, "subset": null})
    raise ValueError("unsupported SpeechCommands subset") unless subset in [null, "training", "validation", "testing"]
    url = "http://download.tensorflow.org/data/#{url}.tar.gz" if url in ["speech_commands_v0.01", "speech_commands_v0.02"]
    @root = root.to_str
    @archive = path(root, folder_in_archive)
    base = fs.Path(url).basename.split(".tar")[0]
    @path = path(@archive, base)
    if download and not directory?(@path):
      checksums = {"speech_commands_v0.01": "743935421bb51cccdb6bdd152e04c5c70274e935c82119ad7faeec31780d811d",
        "speech_commands_v0.02": "af14739ee7dc311471de98f5f9d2c9191b18aedfe957f4a6ff791c709868ff58"}
      archive = path(root, fs.Path(url).basename)
      download!(url, archive, checksum: checksums[base])
      extract!(archive, @path)
    require_directory!(@path)
    if subset in ["validation", "testing"]:
      file = if subset == "validation" then "validation_list.txt" else "testing_list.txt"
      @items = lines(path(@path, file)).select: $it.strip != ""
      @items = @items.map |line|: path(@path, line.strip)
    else:
      excludes = {}
      if subset == "training":
        ["validation_list.txt", "testing_list.txt"].each |file|:
          lines(path(@path, file)).each |line|:
            excludes[path(@path, line.strip)] = true unless line.strip == ""
      @items = files(@path, depth: 2, suffix: ".wav").select |file|:
        file.contains?("_nohash_") and not file.contains?("_background_noise_") and not excludes.has_key?(file)

  def get_metadata(index):
    file = @items[index]
    relative = file[(@archive.length + 1)...file.length]
    speaker = stem(stem(file)).split("_nohash_")
    (relative, 16000, fs.Path(file).parent.basename, speaker[0], speaker[1].int)

  def [](index):
    row = get_metadata(index)
    (audio, rate) = waveform(path(@archive, row[0]), rate: row[1])
    [audio, rate, *row[2...row.count]].tuple
