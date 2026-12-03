package torchaudio.datasets_test

from torchaudio.datasets import YESNO, LJSPEECH, COMMONVOICE, FluentSpeechCommands, LIBRISPEECH, LibriSpeechBiasing, LIBRITTS, LibriLightLimited, LibriMix, SPEECHCOMMANDS, VCTK_092, DR_VCTK, QUESST14, IEMOCAP, Snips, GTZAN, CMUARCTIC, CMUDict, MUSDB_HQ, TEDLIUM, VoxCeleb1Identification, VoxCeleb1Verification, resources
from torchaudio.datasets.common import path
from torchaudio.datasets.resources import remove_tree!
from torchaudio.io import save_pcm
from torchaudio.io import load, Decoder
from torchaudio.datasets.common import table
from torchaudio.datasets.archive import extract!, sha256
from torch import tensor
from torch.tensor.value import Tensor
from torch.backends import num_threads
from torchaudio.checks_test import check
from torchaudio.dataset_primitives_test import main as primitive_tests

export main, fixtures, cases, snapshot, benchmark

def put(root, relative, contents):
  file = path(root, relative)
  fs.mkdir_p(fs.Path(file).parent)
  fs.write_text(file, contents)

def wav(root, relative, rate: 16000, channels: 1):
  file = path(root, relative)
  fs.mkdir_p(fs.Path(file).parent)
  row = [-1.0, -0.5, 0.0, 0.25, 0.5, 0.75, 0.0, -0.25]
  data = tensor(Array.of(channels): row)
  save_pcm(file, data, rate, encoding: "PCM_S", bits_per_sample: 16)

def fixtures(root):
  fs.mkdir_p(root)
  wav(root, "waves_yesno/0_1_0_1_0_1_0_1.wav", rate: 8000)
  wav(root, "waves_yesno/1_1_0_0_1_1_0_0.wav", rate: 8000)
  put(root, "LJSpeech-1.1/metadata.csv", "LJ001-0001|\"Raw text\"|Normal text\n")
  wav(root, "LJSpeech-1.1/wavs/LJ001-0001.wav", rate: 22050)
  put(root, "train.tsv", "client_id\tpath\tsentence\tup_votes\nclient\tclip.wav\t\"hello\tworld\"\t2\n")
  wav(root, "clips/clip.wav.mp3")
  put(root, "fluent_speech_commands_dataset/data/train_data.csv", ",path,speakerId,transcription,action,object,location\n0,wavs/speakers/s1/f1.wav,s1,turn on lights,activate,lights,kitchen\n")
  wav(root, "fluent_speech_commands_dataset/wavs/speakers/s1/f1.wav")
  wav(root, "LibriSpeech/train-clean-100/1/2/1-2-0001.flac")
  put(root, "LibriSpeech/train-clean-100/1/2/1-2.trans.txt", "1-2-0001 HELLO WORLD HELLO\n")
  wav(root, "LibriTTS/train-clean-100/1/2/1_2_000001_000001.wav", rate: 24000)
  put(root, "LibriTTS/train-clean-100/1/2/1_2_000001_000001.original.txt", "Raw text\n")
  put(root, "LibriTTS/train-clean-100/1/2/1_2_000001_000001.normalized.txt", "Normal text\n")
  wav(root, "librispeech_finetuning/1h/0/clean/1/2/1-2-0001.flac")
  put(root, "librispeech_finetuning/1h/0/clean/1/2/1-2.trans.txt", "1-2-0001 HELLO WORLD\n")
  wav(root, "librispeech_finetuning/9h/clean/3/4/3-4-0001.flac")
  put(root, "librispeech_finetuning/9h/clean/3/4/3-4.trans.txt", "3-4-0001 SECOND\n")
  wav(root, "Libri2Mix/wav8k/min/train-360/mix_clean/a.wav", rate: 8000)
  wav(root, "Libri2Mix/wav8k/min/train-360/s1/a.wav", rate: 8000)
  wav(root, "Libri2Mix/wav8k/min/train-360/s2/a.wav", rate: 8000)
  wav(root, "SpeechCommands/speech_commands_v0.02/yes/a_nohash_0.wav")
  wav(root, "SpeechCommands/speech_commands_v0.02/no/b_nohash_1.wav")
  wav(root, "SpeechCommands/speech_commands_v0.02/_background_noise_/ignore.wav")
  put(root, "SpeechCommands/speech_commands_v0.02/validation_list.txt", "yes/a_nohash_0.wav\n")
  put(root, "SpeechCommands/speech_commands_v0.02/testing_list.txt", "")
  put(root, "VCTK-Corpus-0.92/txt/p225/p225_001.txt", "Hello VCTK\nignored\n")
  wav(root, "VCTK-Corpus-0.92/wav48_silence_trimmed/p225/p225_001_mic2.flac", rate: 48000)
  put(root, "DR-VCTK/DR-VCTK/configurations/train_ch_log.txt", "header one\nheader two\np225_001.wav\tphone\t2\n")
  wav(root, "DR-VCTK/DR-VCTK/clean_trainset_wav_16k/p225_001.wav")
  wav(root, "DR-VCTK/DR-VCTK/device-recorded_trainset_wav_16k/p225_001.wav")
  put(root, "quesst14Database/scoring/language_key_utterances.lst", "quesst14Database/Audio/a.wav nnenglish\nquesst14Database/Audio/b.wav czech\n")
  wav(root, "quesst14Database/Audio/a.wav", rate: 8000)
  wav(root, "quesst14Database/Audio/b.wav", rate: 8000)
  wav(root, "IEMOCAP/Session1/sentences/wav/Ses01F_impro01/Ses01F_impro01_F000.wav")
  put(root, "IEMOCAP/Session1/dialog/EmoEvaluation/Ses01F_impro01.txt", "[0.0 - 1.0]\tSes01F_impro01_F000\thap\t[3, 3, 3]\n")
  wav(root, "SNIPS/train/Amy-train-0.wav")
  put(root, "SNIPS/all.iob.snips.txt", "Amy-train-0 BOS play music EOS\tO O O PlayMusic\n")
  wav(root, "genres/blues/blues.00000.wav", rate: 22050)
  wav(root, "genres/rock/rock.00010.wav", rate: 22050)
  put(root, "ARCTIC/cmu_us_aew_arctic/etc/txt.done.data", "( arctic_a0001 \"Hello Arctic\" )\n")
  wav(root, "ARCTIC/cmu_us_aew_arctic/wav/arctic_a0001.wav", rate: 16000)
  put(root, "cmudict-0.7b", ";;; comment\nHELLO  HH AH0 L OW1\nHELLO(2)  HH EH0 L OW1\n!EXCLAMATION-POINT  EH2 K S K L AH0 M EY1 SH AH0 N P OY2 N T\n(BEGIN-PARENS  P EH1 R AH0 N\n")
  put(root, "cmudict-0.7b.symbols", "HH\nAH0\nL\nOW1\n")
  ["bass", "drums", "other", "vocals"].each |source|: wav(root, "musdb18hq/train/Test Song/#{source}.wav", rate: 44100, channels: 2)
  put(root, "TEDLIUM_release1/train/stm/talk.stm", "talk 1 speaker 0.000125 0.000375 <o,f0,male> hello ted\n")
  put(root, "TEDLIUM_release1/TEDLIUM.150K.dic", "HELLO HH AH L OW\nHELLO HH EH L OW\n")
  wav(root, "TEDLIUM_release1/train/sph/talk.sph")
  payload = fs.read_bytes(path(root, "TEDLIUM_release1/train/sph/talk.sph")).slice(44)
  header = "NIST_1A\n   1024\nchannel_count -i 1\nsample_count -i 8\nsample_rate -i 16000\nsample_n_bytes -i 2\nsample_byte_format -s2 01\nsample_coding -s3 pcm\nend_head\n"
  header += " " * (1024 - header.length)
  fs.File.open(path(root, "TEDLIUM_release1/train/sph/talk.sph"), :write, truncate: true) |file|:
    file.write_all!(header.bytes)
    file.write_all!(payload)
  wav(root, "wav/id10001/youtube/00001.wav")
  wav(root, "wav/id10002/youtube/00002.wav")
  put(root, "iden_split.txt", "1 id10002/youtube/00002.wav\n1 id10001/youtube/00001.wav\n2 id10001/youtube/00001.wav\n")
  put(root, "veri_test.txt", "0 id10001/youtube/00001.wav id10002/youtube/00002.wav\n")

def cases(root):
  [["YESNO", YESNO(root)], ["LJSPEECH", LJSPEECH(root)], ["COMMONVOICE", COMMONVOICE(root)],
    ["FluentSpeechCommands", FluentSpeechCommands(root)], ["LIBRISPEECH", LIBRISPEECH(root)],
    ["LibriSpeechBiasing", LibriSpeechBiasing(root, blist: ["WORLD", "HELLO"])],
    ["LIBRITTS", LIBRITTS(root)], ["LibriLightLimited", LibriLightLimited(root)],
    ["LibriLightLimited.10h", LibriLightLimited(root, subset: "10h")], ["LibriMix", LibriMix(root)],
    ["SPEECHCOMMANDS", SPEECHCOMMANDS(root)], ["SPEECHCOMMANDS.training", SPEECHCOMMANDS(root, subset: "training")],
    ["SPEECHCOMMANDS.validation", SPEECHCOMMANDS(root, subset: "validation")],
    ["VCTK_092", VCTK_092(root)], ["DR_VCTK", DR_VCTK(root)], ["QUESST14", QUESST14(root, "docs")],
    ["QUESST14.all", QUESST14(root, "docs", language: null)], ["IEMOCAP", IEMOCAP(root, sessions: [1])],
    ["Snips", Snips(root, "train", audio_format: "wav")], ["GTZAN", GTZAN(root)],
    ["GTZAN.validation", GTZAN(root, subset: "validation")], ["CMUARCTIC", CMUARCTIC(root)],
    ["CMUDict", CMUDict(root)], ["CMUDict.punctuation", CMUDict(root, false)], ["MUSDB_HQ", MUSDB_HQ(root, "train")],
    ["TEDLIUM", TEDLIUM(root)], ["VoxCeleb1Identification", VoxCeleb1Identification(root)],
    ["VoxCeleb1Verification", VoxCeleb1Verification(root)]]

def snapshot(value):
  if Tensor === value:
    {"shape": value.shape, "values": value.flatten.to_a}
  elif Tuple === value or Array === value:
    value.map |item|: snapshot(item)
  elif Map === value:
    value.transformed_values |item|: snapshot(item)
  else:
    value

def elapsed(start): (Time.monotonic - start).total_nanoseconds.float / 1e9

def benchmark(root, iterations, repeats):
  print "DATASET_META #{Json.generate({threads: num_threads(), iterations:, repeats:})}"
  setup = Array.of(repeats):
    start = Time.monotonic
    data = cases(root)
    elapsed(start)
  print "DATASET_BENCH #{Json.generate({id: "construct_all_28", seconds: setup})}"
  cases(root).each |entry|:
    (name, data) = entry
    5.times: data[0]
    timings = Array.of(repeats):
      start = Time.monotonic
      iterations.times: data[0]
      elapsed(start) / iterations
    print "DATASET_BENCH #{Json.generate({id: name, seconds: timings})}"
  0

def main():
  parser = ArgParser(name: "Audio dataset verification and benchmark")
  parser.arg("--benchmark", type: Bool, default: false)
  parser.arg("--root", default: "build/dataset-fixtures")
  parser.arg("--iterations", type: Int, default: 300)
  parser.arg("--repeats", type: Int, default: 7)
  args = parser.parse_or_raise
  return benchmark(args["root"], args["iterations"], args["repeats"]) if args["benchmark"]
  primitive_tests()
  root = "build/dataset-fixtures"
  remove_tree!(root) if fs.exists?(root)
  fixtures(root)
  output = {}
  cases(root).each |entry|:
    (name, data) = entry
    print "CHECK #{name} #{data.count}"
    check(data.count > 0, "#{name} has samples")
    sample = snapshot(data[0])
    output[name] = {"count": data.count, "sample": sample}
    if name.split(".")[0] in ["FluentSpeechCommands", "LIBRISPEECH", "LibriSpeechBiasing", "LibriMix", "SPEECHCOMMANDS", "QUESST14", "IEMOCAP", "Snips", "VoxCeleb1Identification", "VoxCeleb1Verification"]:
      output[name]["metadata"] = snapshot(data.get_metadata(0))
    check(snapshot(data[-data.count]) == sample, "#{name} Python negative index")
  fs.write_text("build/dataset-sputnik.json", Json.generate(output))
  expected = Json.parse(fs.read_text("tests/fixtures/datasets-current.json"))
  check(output == expected, "all 28 dataset cases match TorchAudio 2.11.1")
  check(CMUDict(root, false)[-1][0] == "(", "CMUDict keeps parentheses punctuation")
  little = path(root, "TEDLIUM_release1/train/sph/talk.sph")
  big = path(root, "big.sph")
  header = fs.read_bytes(little).slice(0, 1024).to_str.replace("-s2 01", "-s2 10")
  payload = fs.read_bytes(little).slice(1024)
  fs.File.open(big, :write, create: true, truncate: true) |file|:
    file.write_all!(header.bytes)
    8.times |index|:
      file.write_all!(payload.slice(index * 2 + 1, 1))
      file.write_all!(payload.slice(index * 2, 1))
  check(snapshot(load(big)[0]) == snapshot(load(little)[0]), "SPHERE little/big endian PCM16")
  check(snapshot(load(big, frame_offset: 2, num_frames: 3)[0])["values"] == [0.0, 0.25, 0.5], "SPHERE range reads")
  # Archive boundary regressions: traversal and links must not escape resources.
  archive_root = "build/dataset-archives"
  remove_tree!(archive_root) if fs.exists?(archive_root)
  extract!("tests/fixtures/dataset-good.tar", archive_root)
  check(fs.read_text(path(archive_root, "nested", "hello.txt")) == "hello\n", "archive extraction")
  ["dataset-traversal.tar", "dataset-symlink.tar"].each |archive|:
    rejected = false
    try:
      extract!(path("tests/fixtures", archive), archive_root)
    rescue IOError:
      rejected = true
    check(rejected, "unsafe archive rejected: #{archive}")
  check(not fs.exists?("build/escape.txt"), "archive traversal did not create an outside file")
  check(sha256(path(archive_root, "nested", "hello.txt")) == "5891b5b522d5df086d0ff0b110fbd9d21bb4fc7163af34d08286a2e846f6be03", "streaming SHA256")
  put(root, "edge.csv", "\n\"\"\r\n\"a\r\nb\",c\n")
  check(table(path(root, "edge.csv")) == [[], [""], ["a\nb", "c"]], "CSV quoted empty fields and Python newline normalization")
  store_root = "build/dataset-resources"
  remove_tree!(store_root) if fs.exists?(store_root)
  store = resources(root: store_root)
  failed = false
  try:
    store.import!("YESNO", source: path(root, "LibriSpeech"))
  rescue IOError:
    failed = true
  check(failed and not fs.exists?(store.path_for("YESNO")), "failed import never publishes a dataset")
  imported = store.import!("YESNO", source: root)
  check(imported.count == 2, "resources import")
  check(snapshot(store.open("YESNO")[0]) == snapshot(imported[0]), "resources reopen")
  check(store.available.count == 22, "all public datasets in resource catalog")
  check(store.path_for("LIBRISPEECH", url: "test-clean") != store.path_for("LIBRISPEECH", url: "train-clean-100"), "subset cache isolation")
  fs.rename(store_root, store_root + "-moved")
  moved = resources(root: store_root + "-moved")
  check(moved.open("YESNO").count == 2, "resources portable after moving book")
  remove_tree!(store_root + "-moved")
  print "PASS 22 datasets, splits, negative indices and book resources"
  0
