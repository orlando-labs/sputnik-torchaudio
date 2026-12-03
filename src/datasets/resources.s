package torchaudio.datasets.resources

from torchaudio.datasets.common import directory?, file?

from torchaudio.datasets.common import path, children
from torchaudio.datasets.yesno import YESNO
from torchaudio.datasets.ljspeech import LJSPEECH
from torchaudio.datasets.commonvoice import COMMONVOICE
from torchaudio.datasets.fluentcommands import FluentSpeechCommands
from torchaudio.datasets.librispeech import LIBRISPEECH
from torchaudio.datasets.librispeech_biasing import LibriSpeechBiasing
from torchaudio.datasets.libritts import LIBRITTS
from torchaudio.datasets.librilight_limited import LibriLightLimited
from torchaudio.datasets.librimix import LibriMix
from torchaudio.datasets.speechcommands import SPEECHCOMMANDS
from torchaudio.datasets.vctk import VCTK_092
from torchaudio.datasets.dr_vctk import DR_VCTK
from torchaudio.datasets.quesst14 import QUESST14
from torchaudio.datasets.iemocap import IEMOCAP
from torchaudio.datasets.snips import Snips
from torchaudio.datasets.gtzan import GTZAN
from torchaudio.datasets.cmuarctic import CMUARCTIC
from torchaudio.datasets.cmudict import CMUDict
from torchaudio.datasets.musdb_hq import MUSDB_HQ
from torchaudio.datasets.tedlium import TEDLIUM
from torchaudio.datasets.voxceleb1 import VoxCeleb1Identification, VoxCeleb1Verification

export ResourceStore, resources
export remove_tree!

native def _canonical(file as Str) -> Str from "sta_dataset_canonical" blocking

def constructors():
  {"YESNO": YESNO, "LJSPEECH": LJSPEECH, "COMMONVOICE": COMMONVOICE,
    "FluentSpeechCommands": FluentSpeechCommands, "LIBRISPEECH": LIBRISPEECH,
    "LibriSpeechBiasing": LibriSpeechBiasing, "LIBRITTS": LIBRITTS,
    "LibriLightLimited": LibriLightLimited, "LibriMix": LibriMix,
    "SPEECHCOMMANDS": SPEECHCOMMANDS, "VCTK_092": VCTK_092, "DR_VCTK": DR_VCTK,
    "QUESST14": QUESST14, "IEMOCAP": IEMOCAP, "Snips": Snips, "GTZAN": GTZAN,
    "CMUARCTIC": CMUARCTIC, "CMUDict": CMUDict, "MUSDB_HQ": MUSDB_HQ,
    "TEDLIUM": TEDLIUM, "VoxCeleb1Identification": VoxCeleb1Identification,
    "VoxCeleb1Verification": VoxCeleb1Verification}

def remove_tree!(directory):
  children(directory).each |entry|:
    if fs.metadata(entry).symlink? or not directory?(entry): fs.remove(entry)
    else: remove_tree!(entry)
  fs.remove(directory)

def copy_tree!(source, destination):
  raise IOError("dataset import does not follow symbolic links: #{source}") if fs.metadata(source).symlink?
  if directory?(source):
    fs.mkdir_p(destination)
    children(source).each |entry|: copy_tree!(entry, path(destination, fs.Path(entry).basename))
  elif file?(source):
    fs.copy(source, destination)
  else:
    raise IOError("unsupported dataset file: #{source}")

class ResourceStore:
  attr root

  def init(root: null):
    base = if root == null then notebook.resource_root else null
    @root = if root != null then root.to_str else path(if base == null then "resources" else base, "datasets")
    @constructors = constructors()
    @manual = ["COMMONVOICE", "FluentSpeechCommands", "LibriMix", "IEMOCAP", "Snips"]

  def available(): @constructors.keys.sorted

  def options(kwargs):
    output = kwargs.transformed_keys: $it.to_str
    raise ArgumentError("resources manages root and download") if output.has_key?("root") or output.has_key?("download")
    output

  def location(name, config):
    raise ValueError("unknown audio dataset: #{name}") unless @constructors.has_key?(name)
    ordered = {}
    config.keys.sorted.each |key|:
      ordered[key] = config[key]
    digest = Digest.sha256(Json.generate(ordered).bytes).hex[0...16]
    path(@root, name, digest)

  def path_for(name, **kwargs): location(name, options(kwargs))

  def open(name, **kwargs):
    config = options(kwargs)
    directory = location(name, config)
    raise IOError("dataset is not in this resource store; use fetch! or import!") unless file?(path(directory, ".sputnik-dataset.json"))
    receipt = Json.parse(fs.read_text(path(directory, ".sputnik-dataset.json")))
    unless receipt["schema"] == "sputnik.audio-dataset.v1" and receipt["dataset"] == name and receipt["options"] == config:
      raise IOError("dataset resource receipt does not match the requested dataset")
    constructor = @constructors[name]
    constructor(directory, **config)

  def fetch!(name, **kwargs):
    config = options(kwargs)
    directory = location(name, config)
    raise ValueError("#{name} requires a local corpus; use import!(name, source: ..., **options)") if @manual.include?(name)
    fs.mkdir_p(fs.Path(directory).parent)
    fs.lock(directory + ".lock", nonblock: false) |lock|:
      return open(name, **config) if file?(path(directory, ".sputnik-dataset.json"))
      raise IOError("unmanaged resource directory already exists: #{directory}") if fs.exists?(directory)
      staging = "#{directory}.#{SecureRandom.hex(8)}.staging"
      fs.mkdir_p(staging)
      try:
        constructor = @constructors[name]
        constructor(staging, download: true, **config)
        fs.write_text(path(staging, ".sputnik-dataset.json"), Json.generate({"schema": "sputnik.audio-dataset.v1", "dataset": name, "options": config, "source": "download", "torchaudio": "2.11.1"}))
        fs.rename(staging, directory)
      ensure:
        remove_tree!(staging) if directory?(staging)
    open(name, **config)

  def import!(name, source:, **kwargs):
    config = options(kwargs)
    directory = location(name, config)
    if (_canonical(directory) + "/").starts_with?(_canonical(source.to_str) + "/"):
      raise ArgumentError("dataset import destination must be outside the source tree")
    fs.mkdir_p(fs.Path(directory).parent)
    fs.lock(directory + ".lock", nonblock: false) |lock|:
      return open(name, **config) if file?(path(directory, ".sputnik-dataset.json"))
      raise IOError("unmanaged resource directory already exists: #{directory}") if fs.exists?(directory)
      raise IOError("import source must be a dataset root directory") unless directory?(source)
      staging = "#{directory}.#{SecureRandom.hex(8)}.staging"
      try:
        copy_tree!(source.to_str, staging)
        constructor = @constructors[name]
        constructor(staging, **config)
        fs.write_text(path(staging, ".sputnik-dataset.json"), Json.generate({"schema": "sputnik.audio-dataset.v1", "dataset": name, "options": config, "source": "import", "torchaudio": "2.11.1"}))
        fs.rename(staging, directory)
      ensure:
        remove_tree!(staging) if directory?(staging)
    open(name, **config)

def resources(root: null): ResourceStore(root:)
