"""Summarize optional Python/VM/native dataset benchmark logs."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys
from importlib.metadata import version

LANES = ("python", "vm", "native")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_worker(path):
    metadata = None
    timings = {}
    for line in path.read_text().splitlines():
        if line.startswith("DATASET_META "):
            metadata = json.loads(line[len("DATASET_META "):])
        elif line.startswith("DATASET_BENCH "):
            row = json.loads(line[len("DATASET_BENCH "):])
            timings[row["id"]] = row["seconds"]
    if metadata is None or len(timings) != 29:
        raise ValueError(f"incomplete worker: {path}")
    if any(len(values) != metadata["repeats"] or any(x <= 0 for x in values) for values in timings.values()):
        raise ValueError(f"invalid timing samples: {path}")
    return metadata, timings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--native-build-log", required=True, type=Path)
    parser.add_argument("--processes", type=int, default=3)
    args = parser.parse_args()
    text = args.native_build_log.read_text()
    report, _ = json.JSONDecoder().raw_decode(text[text.index('{'):])
    if report["status"] != "ok" or not report["native_graph_vm_independent"] or report["native_graph_fallback_code_count"]:
        raise ValueError("full native coverage was not verified")
    package = args.output.parent.parent
    actual = json.loads((package / "build/dataset-sputnik.json").read_text())
    expected = json.loads((package / "build/dataset-python.json").read_text())
    if actual != expected or len(actual) != 28:
        raise ValueError("dataset output validation failed")
    results = {"versions": {"python": sys.version, "torch": version("torch"), "torchaudio": version("torchaudio"), "torchcodec": version("torchcodec")},
               "validation": {"cases": 28, "exact": True,
                               "native_code_bodies": report["native_graph_native_code_count"], "native_fallback": 0},
               "method": {"processes": args.processes, "warmup": 5, "statistic": "median of process medians", "cache": "warm OS cache", "input": "8-frame PCM16 fixtures; TEDLIUM range 4 frames", "order": list(LANES)},
               "profiles": {}}
    markdown = ["# Датасеты: Python / VM / full native", "", "28 конфигураций 22 классов; чтение элемента и создание всех индексов.",
                "Три процесса, семь повторов по 300 чтений, пять прогревочных чтений. Медиана медиан процессов.",
                "Все 28 выходов точно совпали с TorchAudio 2.11.1; native fallback = 0.",
                "Это замер накладных расходов на 8-frame PCM16 fixtures, не throughput длинных записей или сжатых кодеков.",
                "Полный DSP/codec benchmark остаётся в [основном отчёте](python-benchmark-results.md).", ""]
    for threads in (1, 4):
        samples = {lane: {} for lane in LANES}
        for lane in LANES:
            for process in range(1, args.processes + 1):
                metadata, timings = read_worker(args.output / f"{lane}-t{threads}-p{process}.log")
                if metadata["threads"] != threads:
                    raise ValueError(f"thread mismatch: {lane}")
                for name, values in timings.items():
                    samples[lane].setdefault(name, []).append(values)
        rows = {}
        markdown += [f"## {threads} поток(а)", "", "Время в микросекундах. Коэффициент >1 означает быстрее Python.", "",
                     "| Операция | Python | VM | Native | Python/VM | Python/native |", "|---|---:|---:|---:|---:|---:|"]
        for name in samples["python"]:
            row = {}
            for lane in LANES:
                groups = samples[lane][name]
                medians = [statistics.median(values) for values in groups]
                median = statistics.median(medians)
                cv = statistics.stdev(medians) / statistics.mean(medians) if len(medians) > 1 else 0
                row[lane] = {"seconds": median, "process_cv": cv, "samples": groups}
            row["python_vm"] = row["python"]["seconds"] / row["vm"]["seconds"]
            row["python_native"] = row["python"]["seconds"] / row["native"]["seconds"]
            rows[name] = row
            us = [row[lane]["seconds"] * 1e6 for lane in LANES]
            markdown.append(f"| {name} | {us[0]:.3f} | {us[1]:.3f} | {us[2]:.3f} | {row['python_vm']:.2f} | {row['python_native']:.2f} |")
        noisy = sum(any(row[lane]["process_cv"] > .1 for lane in LANES) for row in rows.values())
        markdown += ["", f"Случаев с межпроцессным CV >10% хотя бы в одном lane: {noisy}/29.", ""]
        results["profiles"][str(threads)] = rows
    (args.output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    (args.output / "report.md").write_text("\n".join(markdown) + "\n")
    (args.output / "native-build.json").write_text(json.dumps(report, indent=2) + "\n")
    print(args.output / "report.md")


if __name__ == "__main__":
    main()
