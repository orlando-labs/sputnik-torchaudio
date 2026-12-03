package torchaudio.transforms.amplitude_to_db

from torchaudio.arguments import bind
from torchaudio.transforms.module import AudioModule
from torchaudio.functional import amplitude_to_DB

export AmplitudeToDB

class AmplitudeToDB < AudioModule:
  def init(*args, **kwargs):
    (stype, top_db) = bind(args, kwargs,
      ["stype", "top_db"],
      {"stype": "power", "top_db": null})
    _initialize_registry!
    raise ValueError("stype must be power or magnitude") unless stype in ["power", "magnitude"]
    raise ValueError("top_db must be nonnegative") if top_db != null and top_db < 0
    @multiplier = if stype == "power" then 10.0 else 20.0
    @top_db = top_db

  def forward(x): amplitude_to_DB(x, @multiplier, 1e-10, 0.0, top_db: @top_db)
