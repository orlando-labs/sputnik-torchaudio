package torchaudio.datasets.voxceleb1

from torchaudio.datasets.common import directory?, file?

from torchaudio.datasets.base import AudioDataset
from torchaudio.datasets.common import path, lines, words, suffixless, waveform, require_directory!
from torchaudio.datasets.archive import download!, extract!
from torchaudio.datasets.catalog_data import voxceleb_archives
from torchaudio.arguments import bind

export VoxCeleb1, VoxCeleb1Identification, VoxCeleb1Verification

def file_id(file): suffixless(file, ".wav").split("/")[-3..-1].join("-")

class VoxCeleb1 < AudioDataset:
  def init(root, download: false):
    @root = root.to_str
    @path = path(root, "wav")
    unless directory?(@path):
      require_directory!(@path) unless download
      configs = voxceleb_archives()
      dev = configs["dev"]
      archive = path(root, dev["archive_name"])
      parts = []
      dev["urls"].each.with_index |url, index|:
        part = path(root, fs.Path(url).basename)
        download!(url, part, checksum: dev["checksums"][index])
        parts.push!(part)
      temporary = archive + ".partial"
      try:
        fs.File.open(temporary, :write, create: true, truncate: true) |output|:
          parts.each |part|:
            fs.File.open(part, :read) |input|:
              input.each_chunk(size: 1024 * 1024) |chunk|: output.write_all!(chunk)
        fs.rename(temporary, archive)
      ensure:
        fs.remove(temporary) if fs.exists?(temporary)
      extract!(archive, root)
      test = configs["test"]
      archive = path(root, test["archive_name"])
      download!(test["url"], archive, checksum: test["checksum"])
      extract!(archive, root)

class VoxCeleb1Identification < VoxCeleb1:
  def init(*args, **kwargs):
    (root, subset, meta_url, download) = bind(args, kwargs, ["root", "subset", "meta_url", "download"],
      {"subset": "train", "meta_url": "https://www.robots.ox.ac.uk/~vgg/data/voxceleb/meta/iden_split.txt", "download": false})
    super(root, download:)
    raise ValueError("unsupported VoxCeleb1 subset") unless subset in ["train", "dev", "test"]
    metadata_file = path(root, fs.Path(meta_url).basename)
    download!(meta_url, metadata_file) unless file?(metadata_file)
    split = {"train": "1", "dev": "2", "test": "3"}[subset]
    @items = []
    lines(metadata_file).each |line|:
      fields = words(line)
      @items.push!(fields[1]) if not fields.empty? and fields[0] == split
    @items = @items.sorted

  def get_metadata(index):
    file = @items[index]
    id = file_id(file)
    speaker = id.split("-")[0]
    (file, 16000, speaker[3...speaker.length].int, id)

  def [](index):
    row = get_metadata(index)
    [waveform(path(@path, row[0]), rate: row[1])[0], *row[1...row.count]].tuple

class VoxCeleb1Verification < VoxCeleb1:
  def init(*args, **kwargs):
    (root, meta_url, download) = bind(args, kwargs, ["root", "meta_url", "download"],
      {"meta_url": "https://www.robots.ox.ac.uk/~vgg/data/voxceleb/meta/veri_test.txt", "download": false})
    super(root, download:)
    metadata_file = path(root, fs.Path(meta_url).basename)
    download!(meta_url, metadata_file) unless file?(metadata_file)
    @items = lines(metadata_file).select |line|: line != ""
    @items = @items.map |line|: words(line)

  def get_metadata(index):
    (label, first, second) = @items[index]
    (first, second, 16000, label.int, file_id(first), file_id(second))

  def [](index):
    row = get_metadata(index)
    [waveform(path(@path, row[0]), rate: row[2])[0], waveform(path(@path, row[1]), rate: row[2])[0], *row[2...row.count]].tuple
