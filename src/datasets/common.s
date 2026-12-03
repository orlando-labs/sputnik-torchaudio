package torchaudio.datasets.common

from torchaudio.io import load
import csv

export path, children, files, text, lines, first_line, table, waveform, require_directory!, stem, suffixless
export words, directory?, file?

def words(value): value.replace("\t", " ").replace("\n", " ").replace("\r", " ").split(" ").select: $it != ""

def path(*parts):
  result = parts.reduce(fs.Path("")) |base, part|: base.join(part.to_str).normalize
  result.to_str

def directory?(value): fs.exists?(value) and fs.dir?(value)

def file?(value): fs.exists?(value) and fs.file?(value)

def children(directory):
  return [] unless directory?(directory)
  fs.entries(directory).map |entry|: entry.to_str

def files(directory, depth: 1, suffix: ""):
  output = []
  children(directory).sorted.each |entry|:
    if fs.file?(entry) and entry.ends_with?(suffix):
      output.push!(entry)
    elif depth > 1 and fs.dir?(entry):
      output += files(entry, depth: depth - 1, suffix:)
  output.sorted

native def _latin1(file as Str) -> Str from "sta_dataset_latin1" blocking

def text(file, encoding: "utf8"):
  value = if encoding == "latin1" then _latin1(file.to_str) else fs.read_text(file, limit: null)
  value.replace("\r\n", "\n").replace("\r", "\n")

def lines(file): text(file).split("\n").map: suffixless($it, "\r")

def first_line(file):
  value = text(file)
  index = value.index("\n")
  if index == null then value else value[0..index]

def stem(file): suffixless(fs.Path(file).basename, fs.Path(file).extname)

def suffixless(file, suffix):
  if suffix != "" and file.ends_with?(suffix) then file[0...(file.length - suffix.length)] else file

def require_directory!(directory):
  raise IOError("dataset not found at #{directory}; use download: true or import a local corpus") unless directory?(directory)

def table(file, delimiter: ",", quoting: true, chunk_size: 65536):
  csv.read(file, delimiter:, quoting:, chunk_size:, normalize_newlines: true, bom: "keep")

def waveform(file, rate: null, offset: 0, frames: -1):
  (audio, actual) = load(file.to_str, frame_offset: offset, num_frames: frames)
  raise ValueError("sample rate should be #{rate}, got #{actual}") if rate != null and rate != actual
  (audio, actual)
