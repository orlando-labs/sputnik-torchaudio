package torchaudio.datasets.cmudict

from torchaudio.datasets.common import directory?, file?

from torchaudio.datasets.base import AudioDataset
from torchaudio.datasets.common import path, lines, text, require_directory!
from torchaudio.datasets.archive import download!
from torchaudio.datasets.catalog_data import cmu_punctuation
from torchaudio.arguments import bind

export CMUDict

class CMUDict < AudioDataset:
  attr exclude_punctuations

  def init(*args, **kwargs):
    (root, exclude_punctuations, download, url, url_symbols) = bind(args, kwargs,
      ["root", "exclude_punctuations", "download", "url", "url_symbols"],
      {"exclude_punctuations": true, "download": false, "url": "http://svn.code.sf.net/p/cmusphinx/code/trunk/cmudict/cmudict-0.7b", "url_symbols": "http://svn.code.sf.net/p/cmusphinx/code/trunk/cmudict/cmudict-0.7b.symbols"}, positional_limit: 2)
    @root = root.to_str
    @exclude_punctuations = exclude_punctuations
    require_directory!(root)
    dictionary = path(root, fs.Path(url).basename)
    symbols_file = path(root, fs.Path(url_symbols).basename)
    for (source, target, checksum) in [(url, dictionary, "209a8b4cd265013e96f4658632a9878103b0c5abf62b50d4ef3ae1be226b29e4"), (url_symbols, symbols_file, "408ccaae803641c6d7b626b6299949320c2dbca96b2220fd3fb17887b023b027")]:
      unless file?(target):
        raise IOError("dictionary file missing; set download: true") unless download
        expected = if source.starts_with?("http://svn.code.sf.net/p/cmusphinx/code/trunk/cmudict/") then checksum else null
        download!(source, target, checksum: expected)
    @symbols = lines(symbols_file).map: $it.strip
    @symbols.pop! if @symbols[-1] == ""
    @items = []
    punctuation = cmu_punctuation()
    text(dictionary, encoding: "latin1").split("\n").each |line|:
      next if line == "" or line.starts_with?(";;;")
      fields = line.strip.split("  ")
      word = fields[0]
      if punctuation.include?(word):
        next if exclude_punctuations
        word = if word.starts_with?("...") then "..." else (if word.starts_with?("--") then "--" else word[0])
      word = r"\([0-9]+\)".replace(word, "")
      @items.push!((word, fields[1].split(" ")))

  def [](index): @items[index]

  def symbols(): @symbols.copy
