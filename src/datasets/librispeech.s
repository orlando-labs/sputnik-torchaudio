package torchaudio.datasets.librispeech

from torchaudio.datasets.common import directory?, file?

from torchaudio.datasets.base import AudioDataset
from torchaudio.datasets.common import path, files, stem, lines, waveform, require_directory!
from torchaudio.datasets.archive import download!, extract!
from torchaudio.arguments import bind

export LIBRISPEECH, librispeech_checksum

def librispeech_checksum(subset):
  {"dev-clean": "76f87d090650617fca0cac8f88b9416e0ebf80350acb97b343a85fa903728ab3",
    "dev-other": "12661c48e8c3fe1de2c1caa4c3e135193bfb1811584f11f569dd12645aa84365",
    "test-clean": "39fde525e59672dc6d1551919b1478f724438a95aa55f874b576be21967e6c23",
    "test-other": "d09c181bba5cf717b3dee7d4d592af11a3ee3a09e08ae025c5506f6ebe961c29",
    "train-clean-100": "d4ddd1d5a6ab303066f14971d768ee43278a5f2a0aa43dc716b0e64ecbbbf6e2",
    "train-clean-360": "146a56496217e96c14334a160df97fffedd6e0a04e66b9c5af0d40be3c792ecf",
    "train-other-500": "ddb22f27f96ec163645d53215559df6aa36515f26e01dd70798188350adcb6d2"}[subset]

class LIBRISPEECH < AudioDataset:
  def init(*args, **kwargs):
    (root, url, folder_in_archive, download) = bind(args, kwargs,
      ["root", "url", "folder_in_archive", "download"],
      {"url": "train-clean-100", "folder_in_archive": "LibriSpeech", "download": false})
    checksum = librispeech_checksum(url)
    raise ValueError("unsupported LibriSpeech subset #{url}") if checksum == null
    @root = root.to_str
    @archive = path(root, folder_in_archive)
    @subset = url
    @path = path(@archive, url)
    if download and not directory?(@path):
      archive = path(root, url + ".tar.gz")
      download!("http://www.openslr.org/resources/12/#{url}.tar.gz", archive, checksum:)
      extract!(archive, root)
    require_directory!(@path)
    @items = files(@path, depth: 3, suffix: ".flac").map: stem($it)
    @transcripts = {}

  def get_metadata(index):
    id = @items[index]
    parts = id.split("-")
    transcript_file = path(@path, parts[0], parts[1], "#{parts[0]}-#{parts[1]}.trans.txt")
    unless @transcripts.has_key?(transcript_file):
      content = {}
      lines(transcript_file).each |line|:
        next if line.strip == ""
        split = line.strip.index(" ")
        content[line[0...split]] = line.strip[(split + 1)...line.strip.length]
      @transcripts[transcript_file] = content
    raise IOError("transcript not found for #{id}") unless @transcripts[transcript_file].has_key?(id)
    (path(@subset, parts[0], parts[1], id + ".flac"), 16000, @transcripts[transcript_file][id],
      parts[0].int, parts[1].int, parts[2].int)

  def [](index):
    row = get_metadata(index)
    (audio, rate) = waveform(path(@archive, row[0]), rate: row[1])
    [audio, rate, *row[2...row.count]].tuple
