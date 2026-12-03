package torchaudio.datasets.tedlium

from torchaudio.datasets.common import directory?, file?

from torchaudio.datasets.base import AudioDataset
from torchaudio.datasets.common import path, files, lines, text, stem, words, waveform, require_directory!
from torchaudio.datasets.archive import download!, extract!
from torchaudio.arguments import bind

export TEDLIUM

class TEDLIUM < AudioDataset:
  def init(*args, **kwargs):
    (root, release, subset, download, audio_ext) = bind(args, kwargs,
      ["root", "release", "subset", "download", "audio_ext"], {"release": "release1", "subset": "train", "download": false, "audio_ext": ".sph"})
    releases = {"release1": ["TEDLIUM_release1", "http://www.openslr.org/resources/7/TEDLIUM_release1.tar.gz", "30301975fd8c5cac4040c261c0852f57cfa8adbbad2ce78e77e4986957445f27", "TEDLIUM.150K.dic"],
      "release2": ["TEDLIUM_release2", "http://www.openslr.org/resources/19/TEDLIUM_release2.tar.gz", "93281b5fcaaae5c88671c9d000b443cb3c7ea3499ad12010b3934ca41a7b9c58", "TEDLIUM.152k.dic"],
      "release3": ["TEDLIUM_release-3", "http://www.openslr.org/resources/51/TEDLIUM_release-3.tgz", "ad1e454d14d1ad550bc2564c462d87c7a7ec83d4dc2b9210f22ab4973b9eccdb", "TEDLIUM.152k.dic"]}
    raise ValueError("unsupported TEDLIUM release") unless releases.has_key?(release)
    subset = "train" if subset == null or subset == ""
    raise ValueError("unsupported TEDLIUM subset") unless subset in ["train", "test", "dev"]
    config = releases[release]
    @root = root.to_str
    @base = path(root, config[0])
    @path = if release == "release3" then (if subset == "train" then path(@base, "data") else path(@base, "legacy", subset)) else path(@base, subset)
    @audio_ext = audio_ext
    if download and not directory?(@path):
      archive = path(root, fs.Path(config[1]).basename)
      download!(config[1], archive, checksum: config[2])
      extract!(archive, root)
    require_directory!(@path)
    @dict_path = path(@base, config[3])
    @dictionary = null
    @items = []
    files(path(@path, "stm"), suffix: ".stm").each |file|:
      contents = text(file).split("\n")
      contents.each.with_index |line, index|:
        next if index == contents.count - 1 and line == ""
        @items.push!((stem(file), line + (if index < contents.count - 1 then "\n" else "")))

  def [](index):
    (id, line) = @items[index]
    fields = []
    rest = line
    6.times:
      split = rest.index(" ")
      fields.push!(rest[0...split])
      rest = rest[(split + 1)...rest.length]
    start = Math.floor(fields[3].float * 16000).int
    finish = Math.floor(fields[4].float * 16000).int
    (audio, rate) = waveform(path(@path, "sph", id + @audio_ext), offset: start, frames: finish - start)
    (audio, rate, rest, fields[0], fields[2], fields[5])

  def phoneme_dict():
    if @dictionary == null or @dictionary.empty?:
      @dictionary = {}
      lines(@dict_path).each |line|:
        fields = words(line)
        next if fields.empty?
        @dictionary[fields[0]] = fields[1...fields.count].tuple
    @dictionary.copy
