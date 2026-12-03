package torchaudio.transforms.lfcc

from torchaudio.arguments import bind
from torchaudio.transforms.module import AudioModule
from torchaudio.transforms.spectrogram import Spectrogram as SpectrogramTransform
from torchaudio.transforms.amplitude_to_db import AmplitudeToDB
from torchaudio.functional import linear_fbanks, create_dct
from torchaudio.dsp import project, cepstra

export LFCC

class LFCC < AudioModule:
  attr Spectrogram from @spectrogram
  attr filter_mat
  attr dct_mat
  attr amplitude_to_DB from @db

  def init(*args, **kwargs):
    (sample_rate, n_filter, f_min, f_max, n_lfcc, dct_type, norm, log_lf, speckwargs) = bind(args,
      kwargs,
      ["sample_rate", "n_filter", "f_min", "f_max", "n_lfcc", "dct_type", "norm", "log_lf",
        "speckwargs"],
      {"sample_rate": 16000, "n_filter": 128, "f_min": 0.0, "f_max": null, "n_lfcc": 40, "dct_type":
        2, "norm": "ortho", "log_lf": false, "speckwargs": null})
    _initialize_registry!
    raise ValueError("only DCT-II is supported") unless dct_type == 2
    options = if speckwargs == null then {} else speckwargs
    @spectrogram = SpectrogramTransform(**options)
    raise ValueError("too many LFCC coefficients") if n_lfcc > @spectrogram.n_fft
    high = if f_max == null then sample_rate // 2 else f_max
    @filter_mat = linear_fbanks(@spectrogram.n_fft // 2 + 1, f_min, high, n_filter, sample_rate)
    @dct_mat = create_dct(n_lfcc, n_filter, norm)
    @log_lf = log_lf
    @db = AmplitudeToDB(top_db: 80.0)
    register_buffer!("filter_mat", @filter_mat)
    register_buffer!("dct_mat", @dct_mat)
    register_module!("amplitude_to_DB", @db)
    register_module!("Spectrogram", @spectrogram)

  def forward(waveform): cepstra(project(@spectrogram(waveform), @filter_mat), @dct_mat, @log_lf)

  def _place!(device, dtype):
    @filter_mat = @filter_mat.to(device:, dtype:)
    @dct_mat = @dct_mat.to(device:, dtype:)
    @buffers["filter_mat"] = @filter_mat
    @buffers["dct_mat"] = @dct_mat
