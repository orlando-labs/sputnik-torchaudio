package torchaudio.beamforming

from torch.tensor.value import Tensor
from torch.autograd.context import execution_mode

export psd, rtf_evd, rtf_power, mvdr_weights_souden, mvdr_weights_rtf, apply_beamforming

native def _beamforming(op as Str, inputs, options, mode as Int) from "sta_audio_beamforming"

def _reference(value): if Tensor === value then value._core else value

def _kernel(op, inputs, options):
  handles = inputs.map: if $it == null then null else $it._core
  Tensor(_beamforming(op, handles, options, execution_mode()))

def psd(specgram, mask: null, normalize: true, eps: 1e-10):
  _kernel("psd", [specgram, mask], [normalize, eps])

def rtf_evd(psd_s): _kernel("rtf_evd", [psd_s], [])

def apply_beamforming(beamform_weights, specgram): _kernel("beamform", [beamform_weights, specgram], [])

def mvdr_weights_souden(psd_s, psd_n, reference_channel, diagonal_loading: true, diag_eps: 1e-7, eps: 1e-8):
  _kernel("mvdr_souden", [psd_s, psd_n], [diagonal_loading, diag_eps, eps, _reference(reference_channel)])

def mvdr_weights_rtf(rtf, psd_n, reference_channel: null, diagonal_loading: true, diag_eps: 1e-7, eps: 1e-8):
  _kernel("mvdr_rtf", [rtf, psd_n], [diagonal_loading, diag_eps, eps, _reference(reference_channel)])

def rtf_power(psd_s, psd_n, reference_channel, n_iter: 3, diagonal_loading: true, diag_eps: 1e-7):
  _kernel("rtf_power", [psd_s, psd_n], [diagonal_loading, diag_eps, n_iter, _reference(reference_channel)])
