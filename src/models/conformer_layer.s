package torchaudio.models.conformer_layer

from torchaudio.arguments import bind
from torchaudio.models.module import AudioModel, invoke
from torchaudio.models.dropout import AudioDropout
from torchaudio.models.attention import AudioAttention
from torchaudio.models.conformer_feedforward import FeedForwardModule
from torchaudio.models.conformer_convolution import ConvolutionModule
from torch.nn.layer_norm import LayerNorm

export ConformerLayer

class ConformerLayer < AudioModel:
  def init(*args, **kwargs):
    (input_dim, ffn_dim, num_attention_heads, depthwise_conv_kernel_size, dropout, use_group_norm, convolution_first) = bind(args, kwargs,
      ["input_dim", "ffn_dim", "num_attention_heads", "depthwise_conv_kernel_size", "dropout", "use_group_norm", "convolution_first"],
      {"dropout": 0.0, "use_group_norm": false, "convolution_first": false})
    _initialize_registry!
    @ffn1 = FeedForwardModule(input_dim, ffn_dim, dropout:)
    @self_attn_layer_norm = LayerNorm(input_dim)
    @self_attn = AudioAttention(input_dim, num_attention_heads, dropout:)
    @self_attn_dropout = AudioDropout(dropout)
    @conv_module = ConvolutionModule(input_dim, input_dim, depthwise_conv_kernel_size,
      dropout:, bias: true, use_group_norm:)
    @ffn2 = FeedForwardModule(input_dim, ffn_dim, dropout:)
    @final_layer_norm = LayerNorm(input_dim)
    @convolution_first = convolution_first
    register_module!("ffn1", @ffn1)
    register_module!("self_attn_layer_norm", @self_attn_layer_norm)
    register_module!("self_attn", @self_attn)
    register_module!("self_attn_dropout", @self_attn_dropout)
    register_module!("conv_module", @conv_module)
    register_module!("ffn2", @ffn2)
    register_module!("final_layer_norm", @final_layer_norm)

  def _convolution(x, mutate): x + invoke(@conv_module, x.transpose(0, 1), mutate).transpose(0, 1)

  def _process(x, mask, mutate):
    x = invoke(@ffn1, x, mutate) * 0.5 + x
    x = _convolution(x, mutate) if @convolution_first
    normalized = @self_attn_layer_norm(x)
    attention = if mutate then @self_attn.call!(normalized, mask) else @self_attn(normalized, mask)
    x = invoke(@self_attn_dropout, attention, mutate) + x
    x = _convolution(x, mutate) unless @convolution_first
    @final_layer_norm(invoke(@ffn2, x, mutate) * 0.5 + x)

  def forward(x, key_padding_mask): _process(x, key_padding_mask, false)

  def forward!(x, key_padding_mask): _process(x, key_padding_mask, true)
