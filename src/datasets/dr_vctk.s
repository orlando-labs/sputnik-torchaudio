package torchaudio.datasets.dr_vctk

from torchaudio.datasets.common import directory?, file?

from torchaudio.datasets.base import AudioDataset
from torchaudio.datasets.common import path, table, waveform, require_directory!
from torchaudio.datasets.archive import download!, extract!
from torchaudio.arguments import bind

export DR_VCTK

class DR_VCTK < AudioDataset:
  def init(*args, **kwargs):
    (root, subset, download, url) = bind(args, kwargs, ["root", "subset", "download", "url"],
      {"subset": "train", "download": false, "url": "https://datashare.ed.ac.uk/bitstream/handle/10283/3038/DR-VCTK.zip"}, positional_limit: 2)
    raise ValueError("subset must be train or test") unless subset in ["train", "test"]
    @root = root.to_str
    @subset = subset
    @path = path(root, "DR-VCTK", "DR-VCTK")
    archive = path(root, "DR-VCTK.zip")
    unless directory?(@path):
      require_directory!(@path) unless download or file?(archive)
      download!(url, archive, checksum: "781f12f4406ed36ed27ae3bce55da47ba176e2d8bae67319e389e07b2c9bd769") unless file?(archive)
      extract!(archive, root)
    rows = table(path(@path, "configurations", "#{subset}_ch_log.txt"), delimiter: "\t", quoting: false)
    skip = if subset == "train" then 2 else 1
    @config = {}
    rows[skip...rows.count].each |row|:
      next if row.empty?
      @config[row[0]] = (row[1], row[2].int)
    @items = @config.keys.sorted

  def [](index):
    filename = @items[index]
    fields = filename.split(".")[0].split("_")
    (clean, clean_rate) = waveform(path(@path, "clean_#{@subset}set_wav_16k", filename))
    (noisy, noisy_rate) = waveform(path(@path, "device-recorded_#{@subset}set_wav_16k", filename))
    [clean, clean_rate, noisy, noisy_rate, fields[0], fields[1], *@config[filename]].tuple
