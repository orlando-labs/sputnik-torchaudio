package torchaudio.datasets.librispeech_biasing

from torchaudio.datasets.librispeech import LIBRISPEECH
from torchaudio.arguments import bind

export LibriSpeechBiasing

class LibriSpeechBiasing < LIBRISPEECH:
  attr blist

  def init(*args, **kwargs):
    (root, url, folder_in_archive, download, blist) = bind(args, kwargs,
      ["root", "url", "folder_in_archive", "download", "blist"],
      {"url": "train-clean-100", "folder_in_archive": "LibriSpeech", "download": false, "blist": null})
    super(root, url, folder_in_archive, download)
    @blist = blist

  def get_metadata(index):
    row = super(index)
    selected = []
    candidates = if @blist == null then [] else @blist
    row[2].split(" ").each |word|:
      selected.push!(word) if candidates.include?(word) and not selected.include?(word)
    [*row, selected].tuple
