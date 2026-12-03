package torchaudio.transforms.mvdr

from torchaudio.arguments import bind
from torchaudio.transforms.module import AudioModule
from torchaudio.transforms.psd import PSD
from torchaudio.beamforming import mvdr_weights_rtf, mvdr_weights_souden, rtf_evd, rtf_power, apply_beamforming
from torch.tensor.factories import zeros, ones

export MVDR

class MVDR < AudioModule:
  def init(*args, **kwargs):
    (ref_channel, solution, multi_mask, diag_loading, diag_eps, online) = bind(args, kwargs,
      ["ref_channel", "solution", "multi_mask", "diag_loading", "diag_eps", "online"],
      {"ref_channel": 0, "solution": "ref_channel", "multi_mask": false, "diag_loading": true,
        "diag_eps": 1e-7, "online": false})
    _initialize_registry!
    raise ValueError("unsupported MVDR solution") unless solution in ["ref_channel", "stv_evd", "stv_power"]
    @ref_channel = ref_channel
    @solution = solution
    @multi_mask = multi_mask
    @diag_loading = diag_loading
    @diag_eps = diag_eps
    @online = online
    @psd = PSD(multi_mask:)
    @psd_s = zeros([1])
    @psd_n = zeros([1])
    @mask_sum_s = zeros([1])
    @mask_sum_n = zeros([1])
    register_buffer!("psd_s", @psd_s)
    register_buffer!("psd_n", @psd_n)
    register_buffer!("mask_sum_s", @mask_sum_s)
    register_buffer!("mask_sum_n", @mask_sum_n)

  def stateful?(): @online or super()

  def forward(specgram, mask_s, mask_n: null):
    raise ValueError("online MVDR updates buffers; use call!") if @online
    _process(specgram, mask_s, mask_n)

  def forward!(specgram, mask_s, mask_n: null): _process(specgram, mask_s, mask_n)

  def _process(specgram, mask_s, mask_n):
    dtype = specgram._core.dtype
    raise ValueError("MVDR requires complex input") unless dtype in ["complex64", "complex128"]
    x = if dtype == "complex64" then specgram.to(device: specgram._core.device, dtype: "complex128") else specgram
    mask_n = ones(mask_s.shape, dtype: mask_s._core.dtype, device: mask_s._core.device) - mask_s if mask_n == null
    speech = @psd(x, mask: mask_s)
    noise = @psd(x, mask: mask_n)
    shape = Array.of(x.rank - 2): x.shape[$it]
    reference = zeros(shape, device: x._core.device, dtype: "complex128")
    reference.narrow(-1, @ref_channel, 1).fill!(1)
    if @online:
      smask = if @multi_mask then mask_s.mean(dim: -3) else mask_s
      nmask = if @multi_mask then mask_n.mean(dim: -3) else mask_n
      ssum = smask.sum(dim: -1)
      nsum = nmask.sum(dim: -1)
      if @psd_s.rank != 1:
        speech = @psd_s * (@mask_sum_s / (@mask_sum_s + ssum)).unsqueeze(-1).unsqueeze(-1) + speech / (@mask_sum_s + ssum).unsqueeze(-1).unsqueeze(-1)
        noise = @psd_n * (@mask_sum_n / (@mask_sum_n + nsum)).unsqueeze(-1).unsqueeze(-1) + noise / (@mask_sum_n + nsum).unsqueeze(-1).unsqueeze(-1)
        ssum = @mask_sum_s + ssum
        nsum = @mask_sum_n + nsum
      @psd_s = speech
      @psd_n = noise
      @mask_sum_s = ssum
      @mask_sum_n = nsum
      @buffers["psd_s"] = @psd_s
      @buffers["psd_n"] = @psd_n
      @buffers["mask_sum_s"] = @mask_sum_s
      @buffers["mask_sum_n"] = @mask_sum_n
    weights = null
    if @solution == "ref_channel":
      weights = mvdr_weights_souden(speech, noise, reference, diagonal_loading: @diag_loading, diag_eps: @diag_eps)
    else:
      steering = if @solution == "stv_evd" then rtf_evd(speech) else rtf_power(speech, noise, reference, diagonal_loading: @diag_loading, diag_eps: @diag_eps)
      weights = mvdr_weights_rtf(steering, noise, reference_channel: reference, diagonal_loading: @diag_loading, diag_eps: @diag_eps)
    apply_beamforming(weights, x).to(device: specgram._core.device, dtype:)

  def _place!(device, dtype):
    @psd_s = @psd_s.to(device:, dtype:)
    @psd_n = @psd_n.to(device:, dtype:)
    @mask_sum_s = @mask_sum_s.to(device:, dtype:)
    @mask_sum_n = @mask_sum_n.to(device:, dtype:)
    @buffers["psd_s"] = @psd_s
    @buffers["psd_n"] = @psd_n
    @buffers["mask_sum_s"] = @mask_sum_s
    @buffers["mask_sum_n"] = @mask_sum_n
