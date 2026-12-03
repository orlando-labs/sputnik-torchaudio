package torchaudio.transforms.mfcc

from torchaudio.arguments import bind
from torchaudio.transforms.module import AudioModule
from torchaudio.transforms.mel_spectrogram import MelSpectrogram as MelTransform
from torchaudio.transforms.amplitude_to_db import AmplitudeToDB
from torchaudio.functional import create_dct
from torchaudio.dsp import cepstra

export MFCC

class MFCC < AudioModule:
  attr MelSpectrogram from @mel
  attr amplitude_to_DB from @db
  attr dct_mat from @dct

  def init(*args, **kwargs):
    (sample_rate, n_mfcc, dct_type, norm, log_mels, melkwargs) = bind(args, kwargs,
      ["sample_rate", "n_mfcc", "dct_type", "norm", "log_mels", "melkwargs"],
      {"sample_rate": 16000, "n_mfcc": 40, "dct_type": 2, "norm": "ortho", "log_mels": false,
        "melkwargs": null})
    _initialize_registry!
    raise ValueError("only DCT-II is supported") unless dct_type == 2
    options = if melkwargs == null then {} else melkwargs
    n_mels = if options.has_key?("n_mels") then options["n_mels"] else 128
    raise ValueError("n_mfcc must not exceed n_mels") if n_mfcc > n_mels
    @mel = MelTransform(sample_rate:, **options)
    @db = AmplitudeToDB(top_db: 80.0)
    @log_mels = log_mels
    @dct = create_dct(n_mfcc, n_mels, norm)
    register_buffer!("dct_mat", @dct)
    register_module!("amplitude_to_DB", @db)
    register_module!("MelSpectrogram", @mel)

  def forward(waveform):
    mel = @mel(waveform)
    cepstra(mel, @dct, @log_mels)

  def _place!(device, dtype):
    @dct = @dct.to(device:, dtype:)
    @buffers["dct_mat"] = @dct
