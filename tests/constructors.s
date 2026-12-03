package torchaudio.constructors_test

from torchaudio.transforms import AddNoise, AmplitudeToDB, ComputeDeltas, Convolve, Deemphasis, Fade
from torchaudio.transforms import FFTConvolve, FrequencyMasking, GriffinLim, InverseMelScale, InverseSpectrogram
from torchaudio.transforms import LFCC, Loudness, MFCC, MVDR, MelScale, MelSpectrogram, MuLawDecoding, MuLawEncoding
from torchaudio.transforms import PSD, PitchShift, Preemphasis, RNNTLoss, RTFMVDR, Resample, SlidingWindowCmn
from torchaudio.transforms import SoudenMVDR, SpecAugment, SpectralCentroid, Spectrogram, Speed, SpeedPerturbation
from torchaudio.transforms import TimeMasking, TimeStretch, Vad, Vol
from torchaudio.core import hann_window
from torchaudio.wavernn_test import compare
from torchaudio.checks_test import check, near
from torch.tensor.factories import ones

export main

def decode(value): if (Map === value) and value.has_key?("callable") then (&hann_window) else (&value)

def main():
  factories = {"AddNoise": AddNoise, "AmplitudeToDB": AmplitudeToDB, "ComputeDeltas": ComputeDeltas,
    "Convolve": Convolve, "Deemphasis": Deemphasis, "Fade": Fade, "FFTConvolve": FFTConvolve,
    "FrequencyMasking": FrequencyMasking, "GriffinLim": GriffinLim, "InverseMelScale": InverseMelScale,
    "InverseSpectrogram": InverseSpectrogram, "LFCC": LFCC, "Loudness": Loudness, "MFCC": MFCC,
    "MVDR": MVDR, "MelScale": MelScale, "MelSpectrogram": MelSpectrogram, "MuLawDecoding": MuLawDecoding,
    "MuLawEncoding": MuLawEncoding, "PSD": PSD, "PitchShift": PitchShift, "Preemphasis": Preemphasis,
    "RNNTLoss": RNNTLoss, "RTFMVDR": RTFMVDR, "Resample": Resample, "SlidingWindowCmn": SlidingWindowCmn,
    "SoudenMVDR": SoudenMVDR, "SpecAugment": SpecAugment, "SpectralCentroid": SpectralCentroid,
    "Spectrogram": Spectrogram, "Speed": Speed, "SpeedPerturbation": SpeedPerturbation,
    "TimeMasking": TimeMasking, "TimeStretch": TimeStretch, "Vad": Vad, "Vol": Vol}
  reference = Json.parse(fs.read_bytes("tests/fixtures/constructors-current.json", limit: 16 * 1024 * 1024).to_str)
  reference["cases"].each |row|:
    factory = factories[row["name"]]
    args = row["args"].map |value|: decode((&value))
    options = row["options"]
    positional = factory(*args, **options)
    named = options.copy
    args.each_with_index |value, index|:
      named[row["names"][index]] = (&value)
    keyword = factory(**named)
    state = positional.state_dict
    check(state.keys.sorted == row["buffers"].keys.sorted, "#{row["name"]}: buffer keys")
    row["buffers"].each |key, packet|:
      compare(state[key], packet, "#{row["name"]}: positional buffer #{key}")
      compare(keyword.state_dict[key], packet, "#{row["name"]}: keyword buffer #{key}")
    print "PASS constructor #{row["name"]}"
  input = ones([1, 32])
  near(MelSpectrogram(n_fft: 16, n_mels: 4, onesided: false)(input),
    MelSpectrogram(n_fft: 16, n_mels: 4)(input), 0, "MelSpectrogram onesided is ignored")
  rejected = false
  try:
    Resample(16000, 8000, "sinc_interp_hann", 6, 0.99, null, "float64")
  rescue TypeError:
    rejected = true
  check(rejected, "Resample dtype remains keyword-only")
  0
