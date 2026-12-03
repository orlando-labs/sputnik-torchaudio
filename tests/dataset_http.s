package torchaudio.dataset_http_test

from net.http import Server, ServerResponse
from torchaudio.datasets.archive import download!
from torchaudio.datasets.resources import resources, remove_tree!
from torchaudio.datasets.common import children, path
from torchaudio.checks_test import check

export main

def main():
  root = "build/dataset-http"
  remove_tree!(root) if fs.exists?(root)
  fs.mkdir_p(root)
  server = Server(host: "127.0.0.1", port: 0, workers: 1)
  runner = task.spawn:
    server.serve(max_requests: 3) |request|: ServerResponse.text("hello\n")
  url = "http://127.0.0.1:#{server.port}/archive.tar.gz"
  hash = "5891b5b522d5df086d0ff0b110fbd9d21bb4fc7163af34d08286a2e846f6be03"
  received = 0
  progress = |count|:
    received = count
  try:
    file = path(root, "good")
    download!(url, file, checksum: hash, progress: (&progress))
    check(fs.read_text(file) == "hello\n" and received == 6, "streamed HTTP download and byte progress")
    download!(url, file, checksum: hash)
    failed = false
    try:
      download!(url, path(root, "bad"), checksum: "00")
    rescue IOError:
      failed = true
    check(failed and not fs.exists?(path(root, "bad")), "bad checksum never publishes download")
    store = resources(root: path(root, "resources"))
    failed = false
    try:
      store.fetch!("YESNO", url:)
    rescue IOError:
      failed = true
    check(failed, "resource download reports bad checksum")
    check(children(path(root, "resources", "YESNO")).all? |entry|: not entry.ends_with?(".staging"), "failed fetch removes staging")
    check(children(root).all? |entry|: not entry.ends_with?(".partial"), "failed download removes temporary files")
    runner.wait
  ensure:
    server.close!
  print "PASS dataset HTTP, cache, checksum failure and staging cleanup"
  0
