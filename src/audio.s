package torchaudio.audio

from torchaudio.io import Decoder, save_pcm
from torchaudio.core import positive_rate!
from torchaudio.functional import resample, gain

export Audio, read, stream

# Canonical [..., channels, time] layout, explicit rate, immutable composition.
class Audio:
  attr samples
  attr sample_rate

  def init(samples, sample_rate):
    positive_rate!(sample_rate)
    raise ValueError("Audio expects [channels, time]") unless samples.rank == 2
    @samples = samples
    @sample_rate = sample_rate

  def channels(): @samples.shape[-2]
  def frames(): @samples.shape[-1]
  def duration(): frames / @sample_rate.float

  def mono(): Audio(@samples.mean(dim: -2, keepdim: true), @sample_rate)

  def resampled(rate): Audio(resample(@samples, @sample_rate, rate), rate)

  def gained(db): Audio(gain(@samples, gain_db: db), @sample_rate)

  def slice(start:, frames:):
    raise ValueError("slice must be within audio frames") unless start >= 0 and frames >= 0 and start + frames <= self.frames
    Audio(@samples.narrow(-1, start, frames), @sample_rate)

  def to(device:, dtype: "same"): Audio(@samples.to(device:, dtype:), @sample_rate)

  def through(transform): transform(@samples)

  def save(path, **options):
    save_pcm(path, @samples, @sample_rate, **options)
    self

def read(path, offset: 0, frames: -1, backend: "auto"):
  decoder = Decoder(path, backend:)
  try:
    decoder.seek!(offset)
    Audio(decoder.read!(frames:), decoder.metadata.sample_rate)
  ensure:
    decoder.close!

# Bounded memory and deterministic close, including break/exception in the block.
# Block sizes count source frames. Stateful transforms must carry their own overlap.
def stream(path, frames: 65536, backend: "auto", &block):
  decoder = Decoder(path, backend:)
  try:
    decoder.each(frames:) |samples|:
      block(Audio(samples, decoder.metadata.sample_rate))
  ensure:
    decoder.close!
