package torchaudio.io

from torch.tensor.value import Tensor
from torchaudio.core import positive_rate!

export load, save, info, AudioMetaData, Decoder, list_audio_backends
export load_legacy, save_pcm

native class DecoderCore from "torchaudio.DecoderCore" collected:
  def destroy!() from "sta_decoder_free"
  def metadata() from "sta_metadata"
  def seek!(frame as Int) from "sta_seek" blocking
  def read!(frames as Int, normalize as Bool, channels_first as Bool) from "sta_read" blocking

native def _open(path as Str, backend as Str) from "sta_open" blocking
native def _save(path as Str, data, rate as Int, channels_first as Bool, encoding as Str, bits as Int) from "sta_save" blocking
native def _backends() from "sta_backends"

class AudioMetaData:
  attr sample_rate
  attr num_frames
  attr num_channels
  attr bits_per_sample
  attr encoding

  def init(fields):
    @sample_rate = fields[0]
    @num_frames = fields[1]
    @num_channels = fields[2]
    @bits_per_sample = fields[3]
    @encoding = fields[4]

# A stateful decoder owns a cursor. Each read returns independent Tensor storage.
class Decoder:
  attr metadata

  def init(path, backend: "auto"):
    @core = _open(path.to_str, backend.to_str)
    @metadata = AudioMetaData(@core.metadata)

  def close!(): @core.destroy!

  def seek!(frame):
    @core.seek!(frame)
    self

  def read!(frames: -1, normalize: true, channels_first: true):
    Tensor(@core.read!(frames, normalize, channels_first))

  def each(frames: 65536, &block):
    raise ValueError("block size must be positive") unless Int === frames and frames > 0
    loop:
      data = read!(frames:)
      break if data.shape[-1] == 0
      block(data)
    self

def info(uri, format: null, buffer_size: 4096, backend: null):
  reader = Decoder(uri, backend: if backend == null then "auto" else backend)
  try:
    reader.metadata
  ensure:
    reader.close!

# torchaudio >=2.9 semantics: float32 regardless of normalize. The legacy knobs
# are accepted and ignored, as in load_with_torchcodec. Extended controls live on Decoder.
def load(uri, frame_offset: 0, num_frames: -1, normalize: true, channels_first: true,
    format: null, buffer_size: 4096, backend: null):
  reader = Decoder(uri)
  try:
    reader.seek!(frame_offset)
    [reader.read!(frames: num_frames, normalize: true, channels_first:), reader.metadata.sample_rate].tuple
  ensure:
    reader.close!

def load_legacy(uri, frame_offset: 0, num_frames: -1, normalize: true, channels_first: true,
    format: null, buffer_size: 4096, backend: null):
  reader = Decoder(uri, backend: if backend == null then "auto" else backend)
  try:
    reader.seek!(frame_offset)
    [reader.read!(frames: num_frames, normalize:, channels_first:), reader.metadata.sample_rate].tuple
  ensure:
    reader.close!

# >=2.9 compatibility for the supported WAV output: encoding/format/bit depth
# knobs are ignored. Explicit PCM precision belongs to save_pcm / legacy.save.
def save(uri, src, sample_rate, channels_first: true, format: null,
    encoding: null, bits_per_sample: null, buffer_size: 4096, backend: null, compression: null):
  positive_rate!(sample_rate)
  raise ValueError("save currently supports .wav output only") unless uri.to_str.split(".")[-1] in ["wav", "WAV"]
  raise ValueError("save expects a float32 Tensor") unless src.dtype.to_str == "float32"
  raise ValueError("save expects a 1D or 2D Tensor") unless src.rank in [1, 2]
  data = src
  data = src.reshape(if channels_first then [1, -1] else [-1, 1]) if src.rank == 1
  _save(uri.to_str, data._core, sample_rate, channels_first, "PCM_S", 16)

def save_pcm(uri, src, sample_rate, channels_first: true, compression: null, format: null,
    encoding: null, bits_per_sample: null, buffer_size: 4096, backend: null):
  positive_rate!(sample_rate)
  raise ValueError("save currently supports WAV only") if format != null and format.to_str != "wav"
  raise ValueError("compression is unavailable for PCM WAV") if compression != null
  raise ValueError("save backend is unavailable") if backend != null and backend.to_str != "wav"
  _save(uri.to_str, src._core, sample_rate, channels_first,
    if encoding == null then "auto" else encoding.to_str,
    if bits_per_sample == null then 0 else bits_per_sample)

def list_audio_backends(): _backends()
