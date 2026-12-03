"""Optional external TorchAudio oracle; never required by Sputnik builds/tests."""
import argparse
import json
import time
from pathlib import Path
import torch
import torchaudio.datasets as d


def cases(root):
    return [
        ("YESNO", d.YESNO(root)), ("LJSPEECH", d.LJSPEECH(root)),
        ("COMMONVOICE", d.COMMONVOICE(root)), ("FluentSpeechCommands", d.FluentSpeechCommands(root)),
        ("LIBRISPEECH", d.LIBRISPEECH(root)),
        ("LibriSpeechBiasing", d.LibriSpeechBiasing(root, blist=["WORLD", "HELLO"])),
        ("LIBRITTS", d.LIBRITTS(root)), ("LibriLightLimited", d.LibriLightLimited(root)),
        ("LibriLightLimited.10h", d.LibriLightLimited(root, subset="10h")),
        ("LibriMix", d.LibriMix(root)), ("SPEECHCOMMANDS", d.SPEECHCOMMANDS(root)),
        ("SPEECHCOMMANDS.training", d.SPEECHCOMMANDS(root, subset="training")),
        ("SPEECHCOMMANDS.validation", d.SPEECHCOMMANDS(root, subset="validation")),
        ("VCTK_092", d.VCTK_092(root)), ("DR_VCTK", d.DR_VCTK(root)),
        ("QUESST14", d.QUESST14(root, "docs")),
        ("QUESST14.all", d.QUESST14(root, "docs", language=None)),
        ("IEMOCAP", d.IEMOCAP(root, sessions=[1])),
        ("Snips", d.Snips(root, "train", audio_format="wav")), ("GTZAN", d.GTZAN(root)),
        ("GTZAN.validation", d.GTZAN(root, subset="validation")), ("CMUARCTIC", d.CMUARCTIC(root)),
        ("CMUDict", d.CMUDict(root)), ("CMUDict.punctuation", d.CMUDict(root, False)),
        ("MUSDB_HQ", d.MUSDB_HQ(root, "train")), ("TEDLIUM", d.TEDLIUM(root)),
        ("VoxCeleb1Identification", d.VoxCeleb1Identification(root)),
        ("VoxCeleb1Verification", d.VoxCeleb1Verification(root)),
    ]


def snapshot(value):
    if isinstance(value, torch.Tensor):
        return {"shape": list(value.shape), "values": value.flatten().tolist()}
    if isinstance(value, (tuple, list)):
        return [snapshot(x) for x in value]
    if isinstance(value, dict):
        return {k: snapshot(v) for k, v in value.items()}
    return str(value) if isinstance(value, Path) else value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="build/dataset-fixtures")
    parser.add_argument("--out", default="build/dataset-python.json")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if args.benchmark:
        benchmark(args)
        return
    output = {}
    for name, dataset in cases(args.root):
        print(name, len(dataset), flush=True)
        output[name] = {"count": len(dataset), "sample": snapshot(dataset[0])}
        if hasattr(dataset, "get_metadata"):
            output[name]["metadata"] = snapshot(dataset.get_metadata(0))
    Path(args.out).write_text(json.dumps(output, indent=2) + "\n")


def benchmark(args):
    torch.set_num_threads(args.threads)
    print("DATASET_META " + json.dumps({"threads": torch.get_num_threads(), "iterations": args.iterations, "repeats": args.repeats}), flush=True)
    setup = []
    for _ in range(args.repeats):
        start = time.perf_counter()
        datasets = cases(args.root)
        setup.append(time.perf_counter() - start)
    print("DATASET_BENCH " + json.dumps({"id": "construct_all_28", "seconds": setup}), flush=True)
    for name, dataset in cases(args.root):
        for _ in range(5):
            dataset[0]
        timings = []
        for _ in range(args.repeats):
            start = time.perf_counter()
            for _ in range(args.iterations):
                dataset[0]
            timings.append((time.perf_counter() - start) / args.iterations)
        print("DATASET_BENCH " + json.dumps({"id": name, "seconds": timings}), flush=True)


if __name__ == "__main__":
    main()
