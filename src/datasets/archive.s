package torchaudio.datasets.archive

from torchaudio.datasets.common import directory?, file?

from net.http import Client
from torchaudio.datasets.common import path

export download!, extract!, sha256

native def sha256(file as Str) -> Str from "sta_dataset_sha256" blocking
native def _extract!(archive as Str, destination as Str) from "sta_dataset_extract" blocking

def extract!(archive, destination):
  fs.mkdir_p(destination)
  _extract!(archive.to_str, destination.to_str)

# Stream to a temporary file; checksum/rename publish only a completed download.
def download!(url, destination, checksum: null, progress: null):
  # Official corpus URLs still use HTTP in TorchAudio release metadata.
  if url.starts_with?("http://www.openslr.org/") or url.starts_with?("http://download.tensorflow.org/"):
    url = "https" + url[4...url.length]
  if file?(destination):
    actual = sha256(destination.to_str)
    raise IOError("cached archive checksum mismatch: #{destination}") if checksum != null and not actual.starts_with?(checksum)
    return destination
  fs.mkdir_p(fs.Path(destination).parent)
  temporary = "#{destination}.#{SecureRandom.hex(8)}.partial"
  client = Client(timeout: 120, redirects: :safe)
  response = null
  try:
    response = client.get(url)
    raise IOError("dataset download HTTP #{response.status}: #{url}") unless response.status == 200
    received = 0
    fs.File.open(temporary, :write, create: true, exclusive: true) |file|:
      response.body.each_chunk(size: 1024 * 1024) |chunk|:
        file.write_all!(chunk)
        received += chunk.count
        progress(received) unless (&progress) == null
    actual = sha256(temporary)
    raise IOError("dataset checksum mismatch: #{url}") if checksum != null and not actual.starts_with?(checksum)
    fs.rename(temporary, destination)
    destination
  ensure:
    response.close! unless null === response
    client.close!
    fs.remove(temporary) if fs.exists?(temporary)
