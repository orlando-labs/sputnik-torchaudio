package torchaudio.expanded_test

import torchaudio.functional as F
import torchaudio.compliance.kaldi as K
from torchaudio.transforms import Convolve, FFTConvolve, Fade, TimeStretch, SlidingWindowCmn
from torchaudio.transforms import TimeMasking, FrequencyMasking, SpecAugment, InverseMelScale, LFCC
from torchaudio.transforms import SpectralCentroid, GriffinLim, Speed, SpeedPerturbation, AddNoise, Deemphasis
from torchaudio.transforms import PSD, SoudenMVDR, RTFMVDR, MVDR, Loudness, PitchShift
from torchaudio.transforms import RNNTLoss, Vad
from torch.tensor.factories import tensor, zeros, ones
from torch.tensor.value import Tensor
from torch.autograd.context import no_grad
from torch.autograd import grad
from torchaudio.extended import kernel as extra_kernel
from torchaudio.semantics_test import check, near

export main

FUNCTIONS = {"convolve": &F.convolve, "fftconvolve": &F.fftconvolve,
  "phase_vocoder": &F.phase_vocoder, "sliding_window_cmn": &F.sliding_window_cmn,
  "mask_along_axis": &F.mask_along_axis, "mask_along_axis_iid": &F.mask_along_axis_iid,
  "speed": &F.speed, "lfilter": &F.lfilter, "filtfilt": &F.filtfilt,
  "biquad": &F.biquad, "deemphasis": &F.deemphasis, "contrast": &F.contrast,
  "lowpass_biquad": &F.lowpass_biquad, "highpass_biquad": &F.highpass_biquad,
  "allpass_biquad": &F.allpass_biquad, "bandpass_biquad": &F.bandpass_biquad,
  "bandreject_biquad": &F.bandreject_biquad, "band_biquad": &F.band_biquad,
  "bass_biquad": &F.bass_biquad, "treble_biquad": &F.treble_biquad,
  "equalizer_biquad": &F.equalizer_biquad, "deemph_biquad": &F.deemph_biquad,
  "riaa_biquad": &F.riaa_biquad, "psd": &F.psd, "rtf_evd": &F.rtf_evd,
  "rtf_power": &F.rtf_power, "mvdr_weights_souden": &F.mvdr_weights_souden,
  "mvdr_weights_rtf": &F.mvdr_weights_rtf, "apply_beamforming": &F.apply_beamforming,
  "detect_pitch_frequency": &F.detect_pitch_frequency, "pitch_shift": &F.pitch_shift,
  "loudness": &F.loudness, "frechet_distance": &F.frechet_distance,
  "dither": &F.dither, "overdrive": &F.overdrive, "phaser": &F.phaser,
  "flanger": &F.flanger, "dcshift": &F.dcshift, "rnnt_loss": &F.rnnt_loss,
  "forced_align": &F.forced_align, "merge_tokens": &F.merge_tokens,
  "edit_distance": &F.edit_distance, "vad": &F.vad,
  "kaldi.spectrogram": &K.spectrogram, "kaldi.fbank": &K.fbank, "kaldi.mfcc": &K.mfcc,
  "kaldi.get_mel_banks": &K.get_mel_banks,
  "kaldi.mel_scale": &K.mel_scale, "kaldi.inverse_mel_scale": &K.inverse_mel_scale,
  "kaldi.mel_scale_scalar": &K.mel_scale_scalar, "kaldi.inverse_mel_scale_scalar": &K.inverse_mel_scale_scalar,
  "kaldi.vtln_warp_freq": &K.vtln_warp_freq, "kaldi.vtln_warp_mel_freq": &K.vtln_warp_mel_freq}

TRANSFORMS = {"Convolve": Convolve, "FFTConvolve": FFTConvolve, "Fade": Fade,
  "TimeStretch": TimeStretch, "SlidingWindowCmn": SlidingWindowCmn,
  "TimeMasking": TimeMasking, "FrequencyMasking": FrequencyMasking,
  "SpecAugment": SpecAugment, "InverseMelScale": InverseMelScale, "LFCC": LFCC,
  "SpectralCentroid": SpectralCentroid, "GriffinLim": GriffinLim, "Speed": Speed,
  "SpeedPerturbation": SpeedPerturbation, "AddNoise": AddNoise, "Deemphasis": Deemphasis,
  "PSD": PSD, "SoudenMVDR": SoudenMVDR, "RTFMVDR": RTFMVDR, "MVDR": MVDR,
  "Loudness": Loudness, "PitchShift": PitchShift, "RNNTLoss": RNNTLoss, "Vad": Vad}

def unpack(value, grad: false):
  return value unless Map === value
  if value.has_key?("kind") and value["kind"] == "tensor":
    dtype = value["dtype"]
    complex = dtype in ["complex64", "complex128"]
    real_dtype = if dtype == "complex128" then "float64" else "float32"
    result = tensor(value["data"], dtype: if complex then real_dtype else dtype)
    result = result.view_as_complex if complex
    result.requires_grad!(true) if grad and value["requires_grad"]
    return result
  output = {}
  value.each |key, entry|:
    output[key] = unpack(entry, grad:)
  output

def compare(actual, expected_packet, atol, rtol, label):
  if expected_packet == null:
    check(actual == null, "#{label}: expected null")
  elif not (Map === expected_packet):
    if Float === expected_packet:
      check(Math.abs(actual - expected_packet) <= atol + rtol * Math.abs(expected_packet), "#{label}: scalar result")
    else:
      check(actual == expected_packet, "#{label}: scalar result")
  elif expected_packet["kind"] == "spans":
    check(actual.count == expected_packet["items"].count, "#{label}: span count")
    expected_packet["items"].each_with_index |item, index|:
      span = actual[index]
      check(span.token == item["token"] and span.start == item["start"] and span.end == item["end"], "#{label}: span interval")
      check(Math.abs(span.score - item["score"]) <= atol, "#{label}: span score")
  elif expected_packet["kind"] == "tuple":
    check(actual.count == expected_packet["items"].count, "#{label}: tuple count")
    expected_packet["items"].each_with_index |item, index|:
      compare(actual[index], item, atol, rtol, "#{label}/#{index}")
  else:
    expected = unpack(expected_packet)
    check(Tensor === actual and actual.shape == expected.shape, "#{label}: shape")
    check(actual._core.dtype == expected._core.dtype, "#{label}: dtype")
    actual_values = actual
    expected_values = expected
    if expected_packet["dtype"] in ["complex64", "complex128"]:
      actual_values = actual.resolve_conj.view_as_real
      expected_values = expected.view_as_real
    allowed = expected_values.abs * rtol + atol
    # Kaldi's float32 FFT, mel projection and log backward amplify cancellation
    # near zero. The wheel and Homebrew C++ builds use different CPU kernels.
    # Keep the componentwise oracle bound. Measured wheel/Homebrew differences
    # are <= 8 ulps of the reference norm for values and <= 113 for gradients;
    # log/FFT backward amplifies cancellation. Float64 and other DSP retain
    # their original oracle bounds.
    if expected_packet["dtype"] == "float32" and label.starts_with?("kaldi_") and expected_values.numel > 0:
      scale = expected_values.abs.reshape([-1]).to_a.reduce: Math.max($it1, $it2)
      ulps = if label.contains?("/grad") or label.contains?("/second") then 128 else 8
      allowed = allowed + scale * (ulps * 1.1920928955078125e-7)
    error_sum = (actual_values - expected_values).abs.sum.item
    check(error_sum <= allowed.sum.item, "#{label}: nonfinite or excessive total error")
    failures = (actual_values - expected_values).abs.gt(allowed).sum.item
    if failures != 0:
      mask = (actual_values - expected_values).abs.gt(allowed)
      print "MISMATCH #{label}: actual=#{actual_values.masked_select(mask).to_a.first(8)}, expected=#{expected_values.masked_select(mask).to_a.first(8)}"
    check(failures == 0, "#{label}: #{failures} differing components, abs-sum=#{(actual_values - expected_values).abs.sum.item}")

def main():
  reference = Json.parse(fs.read_bytes("tests/fixtures/dsp-current.json", limit: 16 * 1024 * 1024).to_str)
  check(reference["torchaudio"] == "2.11.1", "reference upstream version")
  reference["cases"].each |row|:
    print "CHECK expanded #{row["id"]}"
    inputs = row["args"].map: unpack($it, grad: true)
    options = unpack(row["options"])
    actual = null
    extra_kernel("seed", [zeros([])], [row["seed"]]) if row.has_key?("seed")
    if row["transform"] == null:
      operation = FUNCTIONS[row["op"]]
      actual = operation(*inputs, **options)
    else:
      factory = TRANSFORMS[row["transform"]]
      module = factory(*row["ctor_args"], **options)
      module.to!(dtype: "float64")
      if row.has_key?("previous_calls"):
        row["previous_calls"].each |call_args|:
          previous = call_args.map: unpack($it)
          module.call!(*previous)
        actual = module.call!(*inputs)
        state = module.state_dict
        row["state"].each |key, entry|:
          compare(state[key], entry, row["atol"], row["rtol"], "#{row["id"]}/state/#{key}")
      else:
        actual = module(*inputs)
    compare(actual, row["expected"], row["atol"], row["rtol"], row["id"])
    if row.has_key?("post_inputs"):
      row["post_inputs"].each_with_index |entry, index|:
        compare(inputs[index], entry, row["atol"], row["rtol"], "#{row["id"]}/input#{index}")
    if row.has_key?("gradients"):
      value = if row["expected"]["kind"] == "tuple" then actual[0] else actual
      if row.has_key?("second_gradients"):
        first = grad([value.square.sum], inputs, create_graph: true, retain_graph: true)
        objective = first.map: $it.square.sum
        loss = objective.reduce: $it1 + $it2
        second = grad([loss], inputs)
        row["gradients"].each_with_index |gradient, index|:
          compare(first[index], gradient, row["atol"], row["rtol"], "#{row["id"]}/grad#{index}")
          compare(second[index], row["second_gradients"][index], row["atol"], row["rtol"], "#{row["id"]}/second#{index}")
      else:
        value.abs.square.sum.backward!
        row["gradients"].each_with_index |gradient, index|:
          compare(inputs[index].grad, gradient, row["atol"], row["rtol"], "#{row["id"]}/grad#{index}") unless gradient == null
  print "PASS #{reference["cases"].count} current TorchAudio DSP value/gradient reference cases"
  0
