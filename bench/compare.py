#!/usr/bin/env python3
"""Reproducible CPU comparison: Sputnik VM, full native, Python TorchAudio.

Optional external tool. Builds and cache preparation finish before measurement.
Numerical validation must pass before speed ratios are published.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import statistics
import struct
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
LANES = ("python", "vm", "native")
OPS = ("spectrogram", "spectrogram_complex", "spectrogram_functional", "inverse_spectrogram",
       "resample_functional", "resample_cached", "mel_scale", "mel", "mfcc", "amplitude_db",
       "deltas", "mu_law_encode", "mu_law_decode", "preemphasis", "vol", "gain", "add_noise",
       "db_to_amplitude", "spectral_centroid")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inputs():
    paths = [ROOT / "CMakeLists.txt", ROOT / "tools/build", ROOT / "tools/compare", ROOT / "cmake/Build.cmake", ROOT.parent / "csv/sputnik.build.yaml",
             ROOT.parent / "torch/cmake/BuildJson.cmake", ROOT.parent / "torch/cmake/TorchProvider.cmake"]
    for directory in (ROOT / "src", ROOT / "native", ROOT / "bench", ROOT / "cmake", ROOT.parent / "torch/src",
                      ROOT.parent / "torch/native", ROOT.parent / "csv/src", ROOT.parent / "csv/native", ROOT.parent / "sputnik-lang/runtime", ROOT.parent / "sputnik-lang/bytecode"):
        paths += [p for p in directory.rglob("*") if p.is_file() and p.suffix in (".s", ".cpp", ".h", ".py", ".txt", ".cmake")]
    return {str(p.resolve()): digest(p) for p in sorted(set(paths))}


def parse_worker(text):
    rows, meta, done = [], None, None
    for line in text.splitlines():
        if line.startswith("AUDIO_META "):
            if meta is not None:
                raise ValueError("duplicate worker metadata")
            meta = json.loads(line[len("AUDIO_META "):])
        elif line.startswith("AUDIO_BENCH "):
            rows.append(json.loads(line[len("AUDIO_BENCH "):]))
        elif line.startswith("AUDIO_DONE "):
            done = json.loads(line[len("AUDIO_DONE "):])
    return dict(meta=meta, rows=rows, done=done)


def validate(sample, config, repeats):
    meta = sample["meta"]
    if not meta or meta["threads"] != config["threads"] or meta["interop_threads"] != 1 or meta["device"] != "cpu":
        raise ValueError("worker thread/device configuration mismatch")
    expected = {s["id"]: s for s in config["cases"]}
    if len(sample["rows"]) != len(expected) or {r["id"] for r in sample["rows"]} != set(expected):
        raise ValueError("missing, extra or duplicate benchmark cases")
    for row in sample["rows"]:
        if row["iterations"] != expected[row["id"]]["iterations"] or len(row["seconds"]) != repeats:
            raise ValueError("invalid repeat/iteration count")
        if any(not math.isfinite(t) or t <= 0 for t in row["seconds"]):
            raise ValueError("invalid benchmark duration")
        if (any(not isinstance(size, int) or size < 0 for size in row["shape"]) or
                row["elements"] != math.prod(row["shape"]) or row["elements"] < 0):
            raise ValueError("invalid result dimensions")
    if not sample["done"] or sample["done"]["worker_seconds"] <= 0:
        raise ValueError("missing worker completion")


def check_artifacts(samples, cases, lanes=("vm", "native")):
    import numpy as np
    by_lane = {s["lane"]: {r["id"]: r for r in s["rows"]} for s in samples}
    results = []
    for spec in cases:
        ref = by_lane["python"][spec["id"]]
        expected = np.fromfile(ref["artifact"], dtype="<f8")
        for lane in lanes:
            row = by_lane[lane][spec["id"]]
            actual = np.fromfile(row["artifact"], dtype="<f8")
            shape_ok = row["shape"] == ref["shape"] and row["dtype"] == ref["dtype"]
            if not shape_ok or actual.shape != expected.shape:
                results.append(dict(id=spec["id"], lane=lane, passed=False, reason="shape/dtype mismatch"))
                continue
            components = ref["elements"] * (2 if ref["dtype"].startswith("complex") else 1)
            if actual.size != components:
                raise ValueError("truncated numerical artifact")
            finite = np.isfinite(actual).all() and np.isfinite(expected).all()
            atol, rtol = spec["atol"], spec["rtol"]
            exact = ref["dtype"].startswith(("int", "uint"))
            differences = np.abs(actual - expected)
            allowed = np.zeros_like(expected) if exact else atol + rtol * np.abs(expected)
            passed = finite and bool(np.all(differences <= allowed))
            results.append(dict(id=spec["id"], lane=lane, passed=bool(passed), atol=0 if exact else atol,
                                rtol=0 if exact else rtol, finite=bool(finite), max_abs=float(differences.max()) if differences.size else 0.0,
                                rms=float(np.sqrt(np.mean(differences ** 2))) if differences.size else 0.0,
                                bad_elements=int(np.count_nonzero(differences > allowed)), elements=int(actual.size)))
    return results


def native_coverage(log, executable):
    text = Path(log).read_text()
    build, _ = json.JSONDecoder().raw_decode(text[text.index("{"):])
    if (build["native_bytecode_fallback"] or not build["native_graph_body_coverage_full"] or
            build["native_graph_vm_fallback_code_count"] or build["native_hash"] != digest(executable)):
        raise ValueError("native coverage/binary provenance mismatch")
    return build


def stats(values):
    mean = statistics.mean(values)
    sd = statistics.stdev(values) if len(values) > 1 else 0
    return dict(median=statistics.median(values), min=min(values), max=max(values),
                cv=sd / mean if mean else 0, process_values=values)


def summarize(samples, cases, validation=()):
    invalid = {(r["lane"], r["id"]) for r in validation if not r["passed"]}
    result = {}
    for spec in cases:
        entry = {}
        for lane in LANES:
            rows = [next(r for r in s["rows"] if r["id"] == spec["id"]) for s in samples if s["lane"] == lane]
            entry[lane] = stats([statistics.median(row["seconds"]) for row in rows])
            entry[lane]["first_call"] = stats([row["first_seconds"] for row in rows])
            entry[lane]["setup"] = stats([row["setup_seconds"] for row in rows])
        for lane in ("vm", "native"):
            entry[lane]["time_ratio_to_python"] = (None if (lane, spec["id"]) in invalid else
                                                    entry[lane]["median"] / entry["python"]["median"])
        result[spec["id"]] = entry
    return result


def markdown(envelope):
    lines = ["# TorchAudio: Python / Sputnik VM / full native", "",
             f"UTC: {envelope['created_at']}. Device: CPU; {envelope['host']['platform']}.", "",
             "Same LibTorch CPU shared-library SHA256 is required. DSP inputs, settings, dtype and threads match.",
             "I/O compares complete implementations: Python TorchCodec/FFmpeg versus Sputnik CoreAudio/PCM-WAV.",
             "Ratios for I/O include codec/backend differences and do not isolate language overhead.", "",
             "Times: median of process medians, milliseconds per operation; ratio <1 means Sputnik is faster.",
             "Warm page cache. Compilation, artifact verification and process startup are outside kernel timers.",
             "first_call is first use of a case in its process, not a cold disk/cache guarantee.", ""]
    lines += [f"Dispatch: {envelope['config'].get('dispatch', 'routed')}; noop is a harness control, never subtracted from API times.", ""]
    for group in envelope["groups"]:
        lines += [f"## {group['threads']} CPU threads", "",
                  "| Case | Python ms | VM ms | Native ms | VM/Python | Native/Python | CV VM/native |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for name, row in group["summary"].items():
            vm_ratio = row["vm"]["time_ratio_to_python"]
            native_ratio = row["native"]["time_ratio_to_python"]
            vm_text = "—" if vm_ratio is None else f"{vm_ratio:.2f}"
            native_text = "—" if native_ratio is None else f"{native_ratio:.2f}"
            lines.append(f"| {name} | {row['python']['median']*1000:.4f} | {row['vm']['median']*1000:.4f} | "
                         f"{row['native']['median']*1000:.4f} | {vm_text} | {native_text} | {row['vm']['cv']:.1%}/{row['native']['cv']:.1%} |")
        differences = [r for r in group["validation"] if not r["passed"]]
        lines += ["", "DSP/lossless checks passed, including full complex components and backward gradients.",
                  f"Lossy backend differences: {len(differences)} lane/case pairs; their speed ratios are suppressed (—).", ""]
        if differences:
            lines += ["| Backend-dependent output | Lane | Max abs | RMS | Differing elements |",
                      "|---|---|---:|---:|---:|"]
            for row in differences:
                lines.append(f"| {row['id']} | {row['lane']} | {row.get('max_abs', 0):.6g} | "
                             f"{row.get('rms', 0):.6g} | {row.get('bad_elements', 0)} |")
            lines += [""]
        for lane in LANES:
            samples = [s for s in group["samples"] if s["lane"] == lane]
            lines.append(f"- {lane}: median process wall {statistics.median(s['wall_seconds'] for s in samples):.3f}s; "
                         f"peak worker RSS {max(s['done']['peak_rss_bytes'] for s in samples)/1024**2:.1f} MiB.")
        lines += [""]
    lines += ["All raw per-repeat times, first-call/setup observations, resource counters, commands, fixture hashes,",
              "versions, source hashes and numerical errors are in results.json. High CV rows need more process repeats.", ""]
    return "\n".join(lines)


def write_wav(path, rate, samples, encoding):
    import numpy as np
    channels, frames = samples.shape
    if encoding == "s16":
        payload = np.rint(samples.T * 32768).clip(-32768, 32767).astype("<i2").tobytes()
        tag, bits = 1, 16
    elif encoding == "s24":
        values = np.rint(samples.T * 8388608).clip(-8388608, 8388607).astype("<i4").reshape(-1).view(np.uint8).reshape(-1, 4)
        payload, tag, bits = values[:, :3].tobytes(), 1, 24
    else:
        payload, tag, bits = samples.T.astype("<f4").tobytes(), 3, 32
    block = channels * (bits // 8)
    header = b"RIFF" + struct.pack("<I", 36 + len(payload)) + b"WAVEfmt " + struct.pack(
        "<IHHIIHH", 16, tag, channels, rate, rate * block, block, bits) + b"data" + struct.pack("<I", len(payload))
    path.write_bytes(header + payload)


def encode(path, rate, samples, codec):
    import av
    import numpy as np
    layout = "mono" if samples.shape[0] == 1 else "stereo"
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream(codec, rate=rate)
        stream.layout = layout
        if codec in ("aac", "libmp3lame"):
            stream.bit_rate = 128000
        for offset in range(0, samples.shape[1], 4096):
            frame = av.AudioFrame.from_ndarray(np.ascontiguousarray(samples[:, offset:offset+4096], dtype=np.float32),
                                               format="fltp", layout=layout)
            frame.sample_rate = rate
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def matrix(directory, smoke=False):
    import numpy as np
    directory.mkdir()
    fixtures = {}
    layouts = [("short", 48000, 480, 1, 1), ("speech", 48000, 48000, 2, 1),
               ("long", 48000, 480000, 1, 1), ("cd", 44100, 44100, 2, 1),
               ("batch", 16000, 16000, 2, 8)]
    if smoke:
        layouts = layouts[:2]
    for name, rate, frames, channels, batch in layouts:
        t = np.arange(frames, dtype=np.float64) / rate
        values = np.stack([0.45*np.sin(2*np.pi*(311+i*41)*t + i*0.12) +
                           0.19*np.sin(2*np.pi*(991+i*13)*t + 0.07) for i in range(channels*batch)])
        path = directory / (name + ".wav")
        write_wav(path, rate, values, "s16")
        shape = [channels, frames] if batch == 1 else [batch, channels, frames]
        fixtures[name] = dict(input=str(path), rate=rate, shape=shape, samples=values)
    cases = []
    def add(name, op, fixture, **overrides):
        source = fixtures[fixture]
        count = source["shape"][-1]
        iterations = 16 if count <= 4800 else 3 if count <= 48000 and len(source["shape"]) == 2 else 1
        row = dict(id=name, op=op, input=source["input"], path=source["input"], shape=source["shape"],
                   rate=source["rate"], dtype="float32", fft=400, hop=160, target_rate=16000,
                   method="sinc_interp_hann", normalized=False, mel_scale="htk", norm=None, log_mels=False,
                   offset=0, frames=-1, channels_first=True, iterations=iterations, atol=2e-5, rtol=3e-4,
                   backend_sensitive=False)
        row.update(overrides)
        cases.append(row)
    for fixture in fixtures:
        ops = ("spectrogram", "resample_cached", "mel", "mfcc", "preemphasis") if smoke else OPS
        for op in ops:
            if fixture == "batch" and op in ("inverse_spectrogram",):
                continue
            add(f"{op}_{fixture}", op, fixture, target_rate=8000 if fixture == "batch" else 16000)
    if not smoke:
        for op in ("spectrogram", "inverse_spectrogram", "resample_cached", "resample_functional", "mel", "mfcc", "add_noise"):
            add(f"{op}_f64", op, "speech", dtype="float64")
        for op in ("resample_cached", "resample_functional"):
            add(f"{op}_kaiser", op, "speech", method="sinc_interp_kaiser")
        add("resample_upsample", "resample_cached", "batch", target_rate=48000)
        for norm in (True, "frame_length"):
            add(f"spectrogram_norm_{norm}", "spectrogram", "speech", normalized=norm)
        add("mel_slaney", "mel", "speech", mel_scale="slaney", norm="slaney")
        add("mfcc_log", "mfcc", "speech", log_mels=True)
        for op in ("spectrogram_backward", "resample_backward", "mel_backward"):
            add(op, op, "speech")
        for op in ("setup_resample", "setup_window", "setup_mel", "setup_linear", "setup_dct"):
            add(op, op, "speech", iterations=16)
    for name in ("short", "speech") if smoke else ("short", "speech", "long", "cd"):
        options = dict(fft=256, hop=80) if name == "short" else {}
        add("pipeline_" + name, "pipeline", name, **options)
        add("feature_plan_" + name, "feature_plan", name, **options)
    # Full/range/channel layout and retained-container decode cases share exact encoded bytes.
    for name in ("speech",) if smoke else ("short", "speech", "long", "cd"):
        source = fixtures[name]
        paths = [("wav_s16", Path(source["input"]))]
        if not smoke and name in ("speech", "long"):
            for ext, codec in (("flac", "flac"), ("m4a", "aac"), ("mp3", "libmp3lame")):
                path = directory / f"{name}.{ext}"
                encode(path, source["rate"], source["samples"], codec)
                paths.append((ext, path))
            for encoding in ("s24", "f32"):
                path = directory / f"{name}_{encoding}.wav"
                write_wav(path, source["rate"], source["samples"], encoding)
                paths.append(("wav_" + encoding, path))
        for fmt, path in paths:
            for op in ("decode_full", "decode_range", "decode_reused"):
                offset = 0 if op == "decode_full" else max(0, source["shape"][-1] - source["rate"]//10)
                frames = -1 if op == "decode_full" else source["rate"]//20
                add(f"{op}_{fmt}_{name}", op, name, path=str(path), offset=offset, frames=frames,
                    channels_first=op != "decode_range", iterations=3, backend_sensitive=fmt in ("m4a", "mp3"))
            add(f"end_to_end_{fmt}_{name}", "end_to_end", name, path=str(path), iterations=1, backend_sensitive=fmt in ("m4a", "mp3"),
                **(dict(fft=256, hop=80) if name == "short" else {}))
    for fixture in (("short",) if smoke else ("short", "speech", "long")):
        operations = ("convolve", "fftconvolve", "lfilter", "filtfilt", "biquad", "deemphasis", "fade",
                      "phase_vocoder", "cmn", "griffinlim", "frequency_mask", "specaugment", "lfcc",
                      "inverse_mel", "psd", "mvdr", "kaldi_spectrogram", "kaldi_fbank", "kaldi_mfcc")
        for operation in operations:
            add(f"extra_{operation}_{fixture}", "extra_"+operation, fixture,
                iterations=3 if fixture=="short" else 1)
    if not smoke:
        # A two-semitone shift at 48 kHz creates a >2 GiB dense upstream sinc
        # kernel (poorly reducible rational rate). Keep repeated measurements
        # bounded using explicit 8 kHz fixtures; preserve the 48 kHz diagnostic.
        for label, count in (("speech", 8000), ("long", 80000)):
            rate=8000
            t=np.arange(count,dtype=np.float64)/rate
            values=(.45*np.sin(2*np.pi*311*t)+.19*np.sin(2*np.pi*991*t+.07)).reshape(1,-1)
            path=directory/("pitch_"+label+".wav")
            write_wav(path,rate,values,"s16")
            fixtures["pitch_"+label]=dict(input=str(path),rate=rate,shape=[1,count],samples=values)
        for operation in ("loudness", "pitch", "pitch_shift", "vad", "rnnt"):
            for fixture in (("short", "speech") if operation == "rnnt" else ("speech", "long")):
                source="pitch_"+fixture if operation=="pitch_shift" else fixture
                add(f"extra_{operation}_{fixture}", "extra_"+operation, source, iterations=1)
        for operation in ("lfilter", "phase_vocoder", "kaldi_mfcc", "mvdr"):
            add(f"extra_{operation}_f64", "extra_"+operation, "speech", dtype="float64", iterations=1)
    if not smoke:
        for operation in ("wavernn_forward", "wavernn_infer"):
            for fixture in ("short", "speech"):
                add(f"extra_{operation}_{fixture}", "extra_"+operation, fixture, iterations=1)
    add("harness_noop", "noop", "short", iterations=1000)
    return cases


def command_run(command, env, log, timeout=900):
    started = time.perf_counter()
    result = subprocess.run([str(x) for x in command], cwd=ROOT, env=env, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
    wall = time.perf_counter() - started
    Path(log).write_text(result.stdout)
    if result.returncode:
        raise RuntimeError(f"command failed ({result.returncode}), see {log}:\n{result.stdout[-3000:]}")
    return result.stdout, wall


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", type=Path, default=ROOT / "build/python-benchmark/bin/python")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--processes", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--dispatch", choices=("routed", "prepared"), default="routed")
    parser.add_argument("--smoke", action="store_true", help="small development matrix, explicitly labelled in report")
    parser.add_argument("--skip-build", action="store_true", help="requires matching saved build stamp")
    parser.add_argument("--strict-backends", action="store_true", help="also stop on lossy CoreAudio/FFmpeg value differences")
    args = parser.parse_args(argv)
    if min(*args.threads, args.processes, args.repeats) <= 0 or args.warmup < 0:
        parser.error("counts must be positive and warmup nonnegative")
    return args


def main():
    args = parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    env.update(PYTORCH_ENABLE_MPS_FALLBACK="0", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    # PyAV's wheel supplies FFmpeg shared libraries. Expose matching SONAMEs in
    # a local directory, without modifying installed wheels or system libraries.
    ffmpeg_libraries = {}
    if sys.platform == "darwin":
        av_dir = Path(subprocess.check_output([str(args.python.absolute()), "-c",
                     "import av,pathlib; print(pathlib.Path(av.__file__).parent / '.dylibs')"], text=True).strip())
        links = output / "ffmpeg-libs"
        links.mkdir()
        for library in sorted(av_dir.glob("lib*.dylib")):
            match = re.match(r"(lib(?:avutil|avcodec|avformat|avdevice|avfilter|swscale|swresample))\.(\d+)\.", library.name)
            if match:
                (links / f"{match[1]}.{match[2]}.dylib").symlink_to(library)
                ffmpeg_libraries[str(library)] = digest(library)
        env["DYLD_LIBRARY_PATH"] = str(links) + (":" + env["DYLD_LIBRARY_PATH"] if env.get("DYLD_LIBRARY_PATH") else "")
    # Preserve the venv interpreter symlink: resolving it would silently run
    # the system interpreter with a different site-packages directory.
    reference = [args.python.absolute(), ROOT / "bench/python_reference.py"]
    probe_text, _ = command_run(reference + ["--probe"], env, output / "probe.log")
    probe = parse_worker(probe_text)["meta"]
    probe["libtorch_cpu_sha256"] = digest(probe["libtorch_cpu_path"])
    probe["openmp_sha256"] = digest(probe["openmp_path"]) if probe.get("openmp_path") else None
    prefix = Path(probe["libtorch_prefix"])
    env.update(LIBTORCH_PREFIX=str(prefix), LIBTORCH_INCLUDE_DIR=str(prefix / "include"),
               LIBTORCH_LIBRARY_DIR=str(prefix / "lib"), TORCHAUDIO_ONNX_NAMESPACE="onnx_torch")
    sputnik = Path(env.get("SPUTNIK_ROOT", ROOT.parent / "sputnik-lang")) / "build/sputnik"
    native = ROOT / "build/bin/torchaudio.comparison"
    vm_manifest = ROOT / "build/comparison-vm.build.json"
    build_log = ROOT / "build/comparison-native-build.log"
    stamp_path = ROOT / "build/comparison-build-stamp.json"
    provenance = inputs()
    stamp_expected = dict(sources=provenance, python_probe=probe, sputnik_sha256=digest(sputnik),
                          compiler=subprocess.check_output([os.environ.get("CXX", "clang++"), "--version"], text=True))
    if args.skip_build:
        stamp = json.loads(stamp_path.read_text())
        if stamp["inputs"] != stamp_expected or stamp["native_sha256"] != digest(native) or stamp["vm_manifest_sha256"] != digest(vm_manifest):
            raise ValueError("stale --skip-build artifacts; rebuild required")
    else:
        command_run([ROOT / "tools/build", "bench/comparison.s", "--prepare-vm"], env, output / "build-vm.log")
        shutil.copyfile(ROOT / "build/torchaudio.comparison.build.json", vm_manifest)
        text, _ = command_run([ROOT / "tools/build", "bench/comparison.s"], env, output / "build-native.log", timeout=1800)
        build_log.write_text(text)
        native_coverage(build_log, native)
        stamp_path.write_text(json.dumps(dict(inputs=stamp_expected, native_sha256=digest(native),
                                              vm_manifest_sha256=digest(vm_manifest)), indent=2))
    native_coverage(build_log, native)
    cases = matrix(output / "fixtures", args.smoke)
    fixtures = {str(p): digest(p) for p in (output / "fixtures").iterdir()}
    commands = {"python": reference, "vm": [sputnik, "run", vm_manifest, "--grant", "ffi", "--grant", "fs.read", "--grant", "fs.write", "--"],
                "native": [native]}
    envelope = dict(schema="torchaudio.comparison.v1", created_at=datetime.now(timezone.utc).isoformat(),
                    host=dict(platform=platform.platform(), machine=platform.machine()),
                    config=dict(smoke=args.smoke, processes=args.processes, repeats=args.repeats, warmup=args.warmup,
                                threads=args.threads, dispatch=args.dispatch, strict_backends=args.strict_backends, cases=cases), python=probe, source_hashes=provenance,
                    fixtures=fixtures, ffmpeg_libraries=ffmpeg_libraries,
                    commands={k:list(map(str,v)) for k,v in commands.items()}, groups=[])
    raw_path = output / "raw.json"
    for threads in args.threads:
        group = dict(threads=threads, validation=[], samples=[], preflight=[])
        envelope["groups"].append(group)
        profile_env = dict(env, OMP_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS=str(threads),
                           MKL_NUM_THREADS=str(threads), VECLIB_MAXIMUM_THREADS=str(threads))
        config = dict(threads=threads, cases=cases)
        config_path = output / f"config-{threads}.json"
        config_path.write_text(json.dumps(config))
        def execute(lane, suffix, verification=False):
            artifacts = output / f"artifacts-{threads}-{lane}"
            if verification:
                artifacts.mkdir()
            cmd = commands[lane] + ["--config", config_path, "--repeats", "1" if verification else str(args.repeats),
                                    "--warmup", "0" if verification else str(args.warmup), "--dispatch", args.dispatch]
            if verification:
                cmd += ["--artifacts", artifacts]
            text, wall = command_run(cmd, profile_env, output / f"{threads}-{lane}-{suffix}.log")
            sample = parse_worker(text)
            sample.update(lane=lane, wall_seconds=wall, process=suffix)
            validate(sample, config, 1 if verification else args.repeats)
            if sample["meta"]["torch_version"].split("+")[0] != probe["torch_version"].split("+")[0]:
                raise ValueError("LibTorch version mismatch")
            if digest(sample["meta"]["libtorch_cpu_path"]) != probe["libtorch_cpu_sha256"]:
                raise ValueError("loaded LibTorch CPU binary differs from Python reference")
            if lane != "python" and sample["meta"].get("extension_parallel_backend") == "openmp":
                if digest(sample["meta"]["extension_openmp_path"]) != probe["openmp_sha256"]:
                    raise ValueError("extension loaded a different OpenMP runtime from Python")
            return sample
        for lane in LANES:
            print(f"Validating {threads} threads: {lane}", flush=True)
            group["preflight"].append(execute(lane, "verify", True))
            raw_path.write_text(json.dumps(envelope, indent=2))
        group["validation"] = check_artifacts(group["preflight"], cases)
        raw_path.write_text(json.dumps(envelope, indent=2))
        by_id = {s["id"]: s for s in cases}
        failed = [r for r in group["validation"] if not r["passed"] and
                  (args.strict_backends or not by_id[r["id"]]["backend_sensitive"] or r.get("reason") or not r.get("finite", True))]
        if failed:
            raise ValueError(f"numerical validation failed; performance ratios suppressed: {failed[:12]}")
        group["checks"] = dict(dsp_lossless_passed=True,
                               all_outputs_equivalent=all(r["passed"] for r in group["validation"]),
                               lossy_differences=sum(not r["passed"] for r in group["validation"]))
        for repeat in range(args.processes):
            order = LANES[repeat % 3:] + LANES[:repeat % 3]
            for lane in order:
                print(f"Measuring {threads} threads, process {repeat+1}/{args.processes}: {lane}", flush=True)
                group["samples"].append(execute(lane, f"measure-{repeat}"))
                raw_path.write_text(json.dumps(envelope, indent=2))
        group["summary"] = summarize(group["samples"], cases, group["validation"])
    if inputs() != provenance or any(digest(path) != value for path, value in fixtures.items()):
        raise ValueError("benchmark inputs changed during measurement")
    (output / "results.json").write_text(json.dumps(envelope, indent=2))
    (output / "report.md").write_text(markdown(envelope))
    print(output / "report.md")


if __name__ == "__main__":
    main()
