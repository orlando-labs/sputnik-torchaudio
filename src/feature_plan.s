package torchaudio.feature_plan

from torch.backends import execution_batch
from torchaudio.audio import Audio
from torchaudio.transforms import MelSpectrogram, AmplitudeToDB, Resample

export FeaturePlan

# A reusable preprocessing plan. Sample rate travels with Audio, and all cached
# tensors have explicit placement. CPU operators execute inline; accelerator
# transfers and operators share one execution_batch.
class FeaturePlan:
  attr sample_rate

  def init(sample_rate: 16000, source_rate: null, mono: true, n_fft: 400,
      hop_length: 160, n_mels: 80, log_db: true, device: "cpu", dtype: "float32"):
    @sample_rate = sample_rate
    @source_rate = if source_rate == null then sample_rate else source_rate
    @mono = mono
    @device = device.to_str
    @dtype = dtype.to_str
    @log_db = log_db
    @resample = Resample(orig_freq: @source_rate, new_freq: sample_rate, dtype:)
    @mel = MelSpectrogram(sample_rate:, n_fft:, hop_length:, n_mels:)
    @db = AmplitudeToDB(top_db: 80.0)
    @resample.to!(device:, dtype:)
    @mel.to!(device:, dtype:)

  def call(audio):
    raise TypeError("FeaturePlan expects Audio") unless Audio === audio
    raise ValueError("source sample rate does not match FeaturePlan") unless audio.sample_rate == @source_rate
    return _features(audio) if @device == "cpu" and audio.samples._core.device == "cpu"
    execution_batch: _features(audio)

  def _features(audio):
    x = audio.samples
    x = x.to(device: @device, dtype: @dtype) unless x._core.device == @device and x._core.dtype == @dtype
    x = x.mean(dim: -2, keepdim: true) if @mono
    x = @resample(x)
    mel = @mel(x)
    if @log_db then @db(mel) else mel
