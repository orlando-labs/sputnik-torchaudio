package torchaudio.dataset_primitives_test

from torchaudio.datasets.common import path, table, lines, stem
from torchaudio.checks_test import check

export main

def main():
  directory = "build/dataset-primitives"
  fs.mkdir_p(directory)
  file = path(directory, "metadata.csv")
  fs.write_text(file, "name,text\r\na,\"hello, world\"\r\nb,\"a\"\"quote\nnext\"\n")
  parsed = table(file)
  check(parsed == [["name", "text"], ["a", "hello, world"], ["b", "a\"quote\nnext"]], "CSV quoting, CRLF and embedded newline: #{Json.generate(parsed)}")
  check(stem("abc/thing.wav") == "thing", "dataset file stem")
  fs.write_text(file, "\n\"\"\r\nα,\"😀\r\nмир\"\r\nz,\"a\"\"b\"")
  [1, 2, 7, 65536].each |chunk_size|:
    check(table(file, chunk_size:) == [[], [""], ["α", "😀\nмир"], ["z", "a\"b"]], "CSV UTF-8, quotes, empty rows and CRLF across chunks #{chunk_size}")
  fs.write_text(file, "a,b\rc,d\r")
  check(table(file, chunk_size: 1) == [["a", "b"], ["c", "d"]], "CSV lone CR line endings")
  fs.write_text(file, Hex.decode("efbbbf").to_str + "name,text\na,b\n")
  check(table(file)[0][0] == Hex.decode("efbbbf").to_str + "name", "dataset CSV keeps UTF-8 BOM like Python open(encoding=utf8)")
  fs.write_text(file, "id|text\n" + "a|привет мир\n" * 20000)
  large = table(file, delimiter: "|", quoting: false)
  check(large.count == 20001 and large[-1] == ["a", "привет мир"], "streamed corpus metadata: 20000 rows")
  print "PASS dataset primitives"
  0
