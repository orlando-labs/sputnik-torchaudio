"""Optional external reference; package tests consume its checked-in JSON data."""
import hashlib
import json
from pathlib import Path
import torch
import torchaudio
from torchaudio import functional as F, transforms as T
from torchaudio.compliance import kaldi as K

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(1)
rows = []


def packet(value):
    if isinstance(value, torch.Tensor):
        data = torch.view_as_real(value.detach().resolve_conj()) if value.is_complex() else value.detach()
        return dict(kind="tensor", dtype=str(value.dtype).split(".")[-1], data=data.tolist(),
                    requires_grad=value.requires_grad)
    if isinstance(value, tuple):
        return dict(kind="tuple", items=[packet(v) for v in value])
    if isinstance(value,list) and value and isinstance(value[0],F.TokenSpan):
        return dict(kind="spans",items=[vars(v) for v in value])
    return value


def signal(shape=(2, 32), grad=True, dtype=torch.float64):
    count = torch.tensor(shape).prod().item()
    x = (torch.arange(count, dtype=torch.float64) * 0.173).sin().reshape(shape) * 0.3 + 0.013
    return x.to(dtype).detach().requires_grad_(grad)


def add(name, args, options=None, constructor=None, ctor_args=(), grad=True, ident=None):
    options = options or {}
    original_args=[packet(a) for a in args]
    op = (getattr(K, name[6:]) if name.startswith("kaldi.") else getattr(F, name)) if constructor is None else getattr(T, constructor)(*ctor_args, **options).to(torch.float64)
    output = op(*args, **options) if constructor is None else op(*args)
    row = dict(id=ident or (constructor or name), op=name, transform=constructor,
               args=original_args, options={k:packet(v) for k,v in options.items()},
               ctor_args=list(ctor_args), expected=packet(output), atol=1e-8, rtol=2e-6)
    if name in ("dither", "dcshift"):
        row["post_inputs"] = [packet(a) for a in args]
    if name=="rnnt_loss":
        # Keep the original strict RNNT allowance for float32 alpha/beta
        # accumulation. The CPU port now preserves upstream arithmetic grouping;
        # the tensor fallback still differentiates logaddexp.
        row["atol"]=1e-6
        row["tolerance_reason"]="float32 alpha/beta accumulation; CPU reference grouping and tensor fallback"
    if grad:
        value = output[0] if isinstance(output, tuple) else output
        value.abs().square().sum().backward()
        row["gradients"] = [packet(a.grad) if isinstance(a, torch.Tensor) and a.requires_grad else None for a in args]
    rows.append(row)


for mode in ("full", "same", "valid"):
    for fft in (False, True):
        name = "fftconvolve" if fft else "convolve"
        add(name, [signal((2, 1, 16)), signal((1, 3, 5))], dict(mode=mode), ident=f"{name}_{mode}")
add("convolve", [signal((5,)), signal((16,))], dict(mode="same"), ident="convolve_swapped")
add("fftconvolve", [torch.tensor([1, 2, 3]), torch.tensor([2, -1])], grad=False, ident="fftconvolve_integer")
for constructor in ("Convolve", "FFTConvolve"):
    add("convolve", [signal(), signal((2, 3))], dict(mode="valid"), constructor=constructor)

for shape in ("linear", "exponential", "logarithmic", "quarter_sine", "half_sine", "unknown"):
    add("fade", [signal()], dict(fade_in_len=5, fade_out_len=9, fade_shape=shape), constructor="Fade", ident="fade_"+shape)

complex_x = torch.complex(signal((2, 5, 9), False), signal((2, 5, 9), False).flip(-1)).requires_grad_()
advance = torch.linspace(0, torch.pi * 2, 5, dtype=torch.float64).unsqueeze(-1)
for rate in (0.8, 1.0, 1.3):
    add("phase_vocoder", [complex_x.detach().clone().requires_grad_(), rate, advance], ident=f"phase_{rate}")
add("phase_vocoder", [complex_x.detach().clone().requires_grad_()],
    dict(hop_length=2, n_freq=5, fixed_rate=1.3), constructor="TimeStretch")

for center in (False, True):
    for var in (False, True):
        add("sliding_window_cmn", [signal((2, 12, 3), False)],
            dict(cmn_window=6, min_cmn_window=4, center=center, norm_vars=var),
            grad=False, ident=f"cmn_{center}_{var}")
add("sliding_window_cmn", [signal((12, 3), False)],
    dict(cmn_window=5, min_cmn_window=3), constructor="SlidingWindowCmn", grad=False)

for name in ("mask_along_axis", "mask_along_axis_iid"):
    add(name, [signal((2, 3, 9)), 4, 0.0, 2], dict(p=0.0), ident=name+"_noop")
    add(name, [signal((2, 3, 9)), 1, 0.0, 2], ident=name+"_zero_width")
add("mask_along_axis", [signal((2, 3, 9))], dict(p=0.0), constructor="TimeMasking", ctor_args=(4,))
add("mask_along_axis", [signal((2, 3, 9))], constructor="FrequencyMasking", ctor_args=(1,))
add("mask_along_axis", [signal((2, 3, 9))], constructor="SpecAugment", ctor_args=(0,4,0,2))

add("inverse_mel", [signal((2, 3, 5))], dict(n_mels=3, sample_rate=16000, driver="gelsd"),
    constructor="InverseMelScale", ctor_args=(9,))
for logarithm in (False, True):
    add("lfcc", [signal((2, 64))], dict(sample_rate=16000, n_filter=6, n_lfcc=4,
        log_lf=logarithm, speckwargs=dict(n_fft=16, hop_length=4)), constructor="LFCC", ident=f"lfcc_{logarithm}")
add("spectral_centroid", [signal((2, 64))], dict(n_fft=16, hop_length=4), constructor="SpectralCentroid", ctor_args=(16000,))
add("griffinlim", [signal((2, 5, 9)).abs().detach().requires_grad_()],
    dict(n_fft=8, hop_length=2, n_iter=2, rand_init=False, length=16), constructor="GriffinLim")

for factor in (0.75, 1.0, 1.5):
    x = signal((2, 32))
    add("speed", [x, 8000, factor], dict(lengths=torch.tensor([32, 19])), ident=f"speed_{factor}")
    add("speed", [signal()], dict(), constructor="Speed", ctor_args=(8000, factor), ident=f"speed_transform_{factor}")
add("speed", [signal()], dict(), constructor="SpeedPerturbation", ctor_args=(8000, [1.0]))
add("add_noise", [signal(), signal(), torch.tensor([10.0, 20.0], dtype=torch.float64)], constructor="AddNoise")

for batching in (True, False):
    a = torch.tensor([[1.0, -.2, .03], [1.5, -.1, .02]], dtype=torch.float64, requires_grad=True)
    b = torch.tensor([[.3, .2, .1], [.2, .1, -.02]], dtype=torch.float64, requires_grad=True)
    add("lfilter", [signal((2, 2, 32)), a, b], dict(clamp=False, batching=batching), ident=f"lfilter_batch_{batching}")
for name in ("lfilter", "filtfilt"):
    add(name, [signal(), torch.tensor([1.2, -.3, .03],dtype=torch.float64,requires_grad=True),
               torch.tensor([.3, .2, .1],dtype=torch.float64,requires_grad=True)], dict(clamp=True))
add("biquad", [signal(), .3, .2, .1, 1.2, -.3, .03])
add("deemphasis", [signal()], dict(coeff=.8))
add("deemphasis", [signal()], dict(coeff=.8), constructor="Deemphasis")
add("contrast", [signal()], dict(enhancement_amount=42.0))
for name in ("lowpass_biquad", "highpass_biquad", "allpass_biquad", "bandpass_biquad", "bandreject_biquad", "band_biquad"):
    add(name, [signal(), 16000, 2000.0])
for name in ("bass_biquad", "treble_biquad"):
    add(name, [signal(), 16000, 3.0])
add("equalizer_biquad", [signal(), 16000, 2000.0, 3.0])
for rate in (44100,48000):
    add("deemph_biquad", [signal(), rate], ident=f"deemph_{rate}")
for rate in (44100,48000,88200,96000):
    add("riaa_biquad", [signal(), rate], ident=f"riaa_{rate}")

# These cases also verify consumption of the process-default RNG. The package
# has no Python dependency; this external generator writes static reference data.
for name in ("mask_along_axis", "mask_along_axis_iid"):
    for axis in (2, 3):
        torch.manual_seed(785)
        add(name, [signal((2, 3, 5, 9)), 4, 0.0, axis], ident=f"{name}_seed_{axis}")
        rows[-1]["seed"] = 785
torch.manual_seed(143)
add("mask_along_axis", [signal((2, 3, 9))], dict(iid_masks=True, zero_masking=False),
    constructor="SpecAugment", ctor_args=(2,4,2,2),ident="specaugment_seed")
rows[-1]["seed"] = 143
torch.manual_seed(444)
add("griffinlim", [signal((2, 5, 9)).abs().detach().requires_grad_()],
    dict(n_fft=8, hop_length=2, n_iter=2, rand_init=True, length=16), constructor="GriffinLim", ident="griffinlim_seed")
rows[-1]["seed"] = 444

for dtype in (torch.float32,torch.float64):
    add("lfilter", [signal((2,32),dtype=dtype),
        torch.tensor([1.2,-.3,.03],dtype=dtype,requires_grad=True),
        torch.tensor([.3,.2,.1],dtype=dtype,requires_grad=True)],
        dict(clamp=False),ident=f"lfilter_{dtype}")

parameters=[signal((1,8)),torch.tensor([1.2,-.3,.03],dtype=torch.float64,requires_grad=True),
            torch.tensor([.3,.2,.1],dtype=torch.float64,requires_grad=True)]
value=F.lfilter(*parameters,clamp=False)
first=torch.autograd.grad(value.square().sum(),parameters,create_graph=True)
second=torch.autograd.grad(sum(g.square().sum() for g in first),parameters)
rows.append(dict(id="lfilter_second",op="lfilter",transform=None,args=[packet(p) for p in parameters],
  options=dict(clamp=False),ctor_args=[],expected=packet(value),atol=1e-8,rtol=2e-6,
  gradients=[packet(p) for p in first],second_gradients=[packet(p) for p in second]))

def spectrum():
    real=signal((2,3,7),False)
    return torch.complex(real,real.flip(-1)*.7+0.01).detach().requires_grad_()

for normalized in (False,True):
    add("psd",[spectrum()],dict(normalize=normalized),ident=f"psd_nomask_{normalized}")
    add("psd",[spectrum()],dict(mask=signal((3,7),False).abs(),normalize=normalized),ident=f"psd_mask_{normalized}")
add("psd",[spectrum()],dict(multi_mask=True),constructor="PSD")
speech=F.psd(spectrum().detach())+.2*torch.eye(2,dtype=torch.complex128)
noise=F.psd(spectrum().detach().flip(-1))+.4*torch.eye(2,dtype=torch.complex128)
steering=F.rtf_evd(speech).detach()
ref=torch.tensor([1.,0.],dtype=torch.float64)
for loading in (False,True):
    for channel in (0,ref):
        s=speech.detach().clone().requires_grad_();n=noise.detach().clone().requires_grad_()
        suffix=f"{loading}_{'int' if isinstance(channel,int) else 'tensor'}"
        add("mvdr_weights_souden",[s,n,channel],dict(diagonal_loading=loading),ident="souden_"+suffix)
        add("mvdr_weights_rtf",[steering.clone().requires_grad_(),noise.clone().requires_grad_()],
            dict(reference_channel=channel,diagonal_loading=loading),ident="rtf_mvdr_"+suffix)
        for iterations in (1,3):
            add("rtf_power",[speech.clone().requires_grad_(),noise.clone().requires_grad_(),channel],
                dict(n_iter=iterations,diagonal_loading=loading),ident=f"rtf_power_{suffix}_{iterations}")
add("rtf_evd",[speech.clone().requires_grad_()])
add("apply_beamforming",[F.mvdr_weights_souden(speech,noise,0).detach().requires_grad_(),spectrum()])
add("beamforming",[spectrum(),speech,noise,0],constructor="SoudenMVDR")
add("beamforming",[spectrum(),steering,noise,0],constructor="RTFMVDR")
for solution in ("ref_channel","stv_evd","stv_power"):
    add("beamforming",[spectrum(),signal((3,7),False).abs()],dict(solution=solution),constructor="MVDR",ident="mvdr_"+solution)

tone=torch.sin(torch.arange(4096,dtype=torch.float64)*2*torch.pi*200/8000).reshape(1,-1)*.2
add("detect_pitch_frequency",[tone,8000],dict(win_length=5),grad=False)
add("pitch_shift",[signal((2,128)),8000,2],dict(n_fft=32,hop_length=8))
add("pitch_shift",[signal((2,128))],dict(n_fft=32,hop_length=8),constructor="PitchShift",ctor_args=(8000,2))
add("loudness",[signal((2,800)),1000])
add("loudness",[signal((2,800))],constructor="Loudness",ctor_args=(1000,))
add("frechet_distance",[signal((3,)),torch.diag(torch.tensor([1.,2.,3.],dtype=torch.float64)).requires_grad_(),
                        signal((3,)),torch.diag(torch.tensor([2.,3.,5.],dtype=torch.float64)).requires_grad_()])
for shaping in (False,True):
    torch.manual_seed(7)
    add("dither",[signal((2,32),False)],dict(noise_shaping=shaping),grad=False,ident=f"dither_{shaping}")
    rows[-1]["seed"]=7
for name in ("overdrive","phaser","flanger"):
    args=[signal((2,64),False)]
    if name!="overdrive":args+=[8000]
    add(name,args,grad=False)
for shift in (-.2,.2):
    add("dcshift",[signal(),shift],ident=f"dcshift_{shift}")
for shift in (-.4,.4):
    add("dcshift",[signal((2,32),False),shift],dict(limiter_gain=.05),grad=False,ident=f"dcshift_limiter_{shift}")
for density in ("RPDF","GPDF"):
    torch.manual_seed(77)
    x=signal((2,32),False)
    add("dither",[x],dict(density_function=density),grad=False,ident="dither_"+density)
    rows[-1]["seed"]=77
    rows[-1]["post_inputs"]=[packet(x)]

for fused in (False,True):
    for reduction in ("none","mean","sum"):
        for clamp in (-1.0,0.0,.03):
            logits=signal((2,4,3,4),True,dtype=torch.float32)
            if not fused:logits=logits.log_softmax(-1).detach().requires_grad_()
            add("rnnt_loss",[logits,torch.tensor([[1,2],[2,1]],dtype=torch.int32),
                torch.tensor([4,3],dtype=torch.int32),torch.tensor([2,1],dtype=torch.int32)],
                dict(fused_log_softmax=fused,reduction=reduction,clamp=clamp),
                ident=f"rnnt_{fused}_{reduction}_{clamp}")
add("rnnt_loss",[signal((1,4,3,4),True,dtype=torch.float32),torch.tensor([[1,2]],dtype=torch.int32),
                torch.tensor([4],dtype=torch.int32),torch.tensor([2],dtype=torch.int32)],constructor="RNNTLoss")
for repeated in (False,True):
    probs=(signal((1,8,4),False,dtype=torch.float32)*3).log_softmax(-1)
    targets=torch.tensor([[1,1 if repeated else 2,3]],dtype=torch.int64)
    add("forced_align",[probs,targets],grad=False,ident=f"forced_{repeated}")
add("merge_tokens",[torch.tensor([0,1,1,0,1,2,2,0]),torch.tensor([0.,.1,.2,0.,.3,.4,.5,0.])],grad=False)
add("edit_distance",["спутник","спутники"],grad=False)
add("edit_distance",[[1,2,3,4],[1,3,5]],grad=False,ident="edit_lists")
for pre in (0.,.1):
    x=torch.zeros((2,8000),dtype=torch.float64)
    x[:,2400:]=torch.sin(torch.arange(5600)*.13)*.3
    add("vad",[x,8000],dict(pre_trigger_time=pre),grad=False,ident=f"vad_{pre}")
add("vad",[torch.zeros(2,800)],constructor="Vad",ctor_args=(8000,),grad=False,ident="vad_silent")

for solution in ("ref_channel", "stv_evd", "stv_power"):
    for multi_mask in (False, True):
        options = dict(online=True, solution=solution, multi_mask=multi_mask)
        model = T.MVDR(**options).to(torch.float64)
        calls = []
        for step in range(3):
            spec = spectrum().detach() * (1 + step * .1)
            mask_shape = (2, 3, 7) if multi_mask else (3, 7)
            args = [spec, signal(mask_shape, False).abs() + .1]
            calls.append([packet(a) for a in args])
            output = model(*args)
        rows.append(dict(id=f"mvdr_online_{solution}_{multi_mask}", op="beamforming", transform="MVDR",
                         args=calls[-1], previous_calls=calls[:-1], options=options, ctor_args=[],
                         expected=packet(output), state={k:packet(v) for k,v in model.state_dict().items()},
                         atol=1e-8, rtol=2e-6))

for dtype in (torch.float32, torch.float64):
    for window in K.WINDOWS:
        for operation in ("spectrogram", "fbank", "mfcc"):
            add("kaldi."+operation, [signal((1, 960), dtype=dtype)], dict(window_type=window),
                ident=f"kaldi_{operation}_{window}_{dtype}")
for operation in ("spectrogram", "fbank", "mfcc"):
    for snip in (False, True):
        options=dict(snip_edges=snip, raw_energy=False, subtract_mean=True, remove_dc_offset=False,
                     round_to_power_of_two=False, frame_length=20.0, preemphasis_coefficient=0.0,
                     energy_floor=0.0, channel=1)
        add("kaldi."+operation,[signal((2, 960))],options,ident=f"kaldi_{operation}_edges_{snip}")
for warp in (.8, 1.0, 1.2):
    add("kaldi.get_mel_banks",[8,512,16000.0,20.0,0.0,100.0,-500.0,warp],grad=False,ident=f"kaldi_banks_{warp}")
    for htk in (False, True):
        for energy in (False, True):
            add("kaldi.mfcc",[signal((1,960))],dict(vtln_warp=warp,htk_compat=htk,use_energy=energy,cepstral_lifter=0.0),
                ident=f"kaldi_mfcc_{warp}_{htk}_{energy}")
add("kaldi.fbank",[signal((1,960))],dict(use_log_fbank=False,use_power=False,use_energy=True,htk_compat=True))
for operation in ("mel_scale", "inverse_mel_scale"):
    add("kaldi."+operation,[torch.tensor([0.,20.,100.,500.,8000.],dtype=torch.float64,requires_grad=True)])
    add("kaldi."+operation+"_scalar",[150.0],grad=False)
for warp in (.8,1.2):
    for operation in ("vtln_warp_freq", "vtln_warp_mel_freq"):
        add("kaldi."+operation,[100.,7500.,20.,8000.,warp,torch.tensor([0.,50.,200.,2000.,7800.,8100.],dtype=torch.float64,requires_grad=True)],
            ident=f"kaldi_{operation}_{warp}")
torch.manual_seed(93)
add("kaldi.fbank",[signal((1,960))],dict(dither=.1),ident="kaldi_dither")
rows[-1]["seed"]=93
add("kaldi.spectrogram",[signal((1,960))],dict(min_duration=1.0),grad=False,ident="kaldi_min_duration")
for dtype in (torch.float32,torch.float64):
    for center in (False,True):
        for variance in (False,True):
            value=signal((2,1000,3),False,dtype)*1000
            add("sliding_window_cmn",[value],dict(cmn_window=6,min_cmn_window=3,center=center,norm_vars=variance),
                grad=False,ident=f"cmn_long_{dtype}_{center}_{variance}")
for operation in ("spectrogram", "fbank", "mfcc"):
    add("kaldi."+operation,[signal((1,2400))],dict(sample_frequency=48000),ident="kaldi_int_rate_"+operation)
add("kaldi.get_mel_banks",[8,2048,48000,20.0,0.0,100.0,-500.0,1.0],grad=False,ident="kaldi_banks_int_rate")

provider = Path(torchaudio.__file__).parent
hashes = {str(p.relative_to(provider)):hashlib.sha256(p.read_bytes()).hexdigest()
          for p in (provider/"functional/functional.py",provider/"functional/filtering.py",provider/"transforms/_transforms.py",provider/"transforms/_multi_channel.py",provider/"compliance/kaldi.py")}
output = ROOT / "tests/fixtures/dsp-current.json"
output.parent.mkdir(exist_ok=True)
output.write_text(json.dumps(dict(torch=torch.__version__,torchaudio=torchaudio.__version__, sources=hashes,cases=rows),indent=2))
print(f"Wrote {len(rows)} independent Python reference cases: {output}")
