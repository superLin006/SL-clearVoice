#!/usr/bin/env python3
"""Build the Audio3A chain or assemble its verified H64 RK3588 bundle."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess


REPO = Path(__file__).resolve().parents[2]
CORE = REPO / "src/audio3a"
BOARD = REPO / "scripts/board"
DPDF = REPO / "models/dpdfnet"
RKNN = REPO / "models/rknn/live"


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_core(args):
    names = (
        "audio_buffer fast_fft linear_aec bark_features neural_res_ans adaptive_agc "
        "transient_crossover spatial_dereverb online_wpe dev2_mvdr wav_file dpdfnet_ans "
        "celt_lpc denoise kiss_fft pitch rnn rnn_data"
    ).split()
    sources = [
        CORE / "tools/p2p_aec/p2p_dut_node.c",
        *(CORE / "src" / f"{n}.c" for n in names),
        *sorted((CORE / "src/webrtc_vad").glob("*.c")),
    ]
    includes = [
        CORE / "include", CORE / "include/rnnoise_v1", CORE / "include/webrtc_vad",
        CORE / "src", args.ort_include,
    ]
    binary = args.output / "bin/p2p_dut_node"
    command = [
        args.cc, "-O3", "-std=gnu11", "-Wall", "-Wextra", "-pthread",
        *args.cpu_flags.split(), *("-I" + str(p) for p in includes),
        *map(str, sources), "-L" + str(args.ort_lib), "-lonnxruntime", "-lm", "-ldl", "-lrt",
        "-Wl,-rpath,$ORIGIN/../lib", "-o", str(binary),
    ]
    subprocess.run(command, check=True)
    metadata = {
        "compiler": subprocess.check_output([args.cc, "--version"], text=True).splitlines()[0],
        "optional_denoisers": False,
        "sources": {str(p.relative_to(REPO)): sha(p) for p in sources},
        "headers": {str(p.relative_to(REPO)): sha(p) for p in sorted((CORE / "include").rglob("*.h"))},
        "binary_sha256": sha(binary),
        "command": command,
    }
    return metadata


def bundle_inputs(args, parser):
    required = {
        "--rknn-include": args.rknn_include,
        "--rknn-lib": args.rknn_lib,
        "--fftw-include": args.fftw_include,
        "--fftw-static": args.fftw_static,
    }
    for flag, value in required.items():
        if value is None:
            parser.error(f"--rk3588-bundle requires {flag}")
    for filename in (
        args.rknn_include / "rknn_api.h", args.rknn_lib / "librknnrt.so",
        args.fftw_include / "fftw3.h", args.fftw_static,
    ):
        if not filename.is_file():
            parser.error(f"Missing {filename}")
    model_meta = RKNN / "nvidia-t32-paired-half.json"
    model = RKNN / "nvidia-t32-paired-half.rknn"
    denoise_model = DPDF / "dpdfnet2.onnx"
    expected = json.loads(model_meta.read_text())["sha256"]
    dpdf_expected = json.loads((DPDF / "manifest.json").read_text())["files"][denoise_model.name]
    for filename, digest in ((model, expected), (denoise_model, dpdf_expected)):
        if not filename.is_file() or sha(filename) != digest:
            parser.error(f"Model checksum mismatch for {filename}")
    return {
        "models/nvidia-t32-spatial-norm.rknn": model,
        "models/nvidia-t32-model.json": model_meta,
        "models/dpdfnet2.onnx": denoise_model,
        "lib/libonnxruntime.so": args.ort_lib / "libonnxruntime.so",
        "lib/librknnrt.so": args.rknn_lib / "librknnrt.so",
        "scripts/replay_audio3a.sh": BOARD / "replay_audio3a.sh",
        "scripts/run_g7_wpe_dpdfnet2_nvidia.sh": CORE / "scripts/run_g7_wpe_dpdfnet2_nvidia.sh",
        "licenses/DPDFNet-LICENSE": DPDF / "LICENSE",
        "licenses/NVIDIA-T32.md": RKNN / "NVIDIA-T32-LICENSE.md",
    }


def assemble(args, files):
    worker = args.output / "bin/nvidia_sb_pcm"
    command = [
        args.cc, "-O3", "-std=c11", "-Wall", "-Wextra", "-Werror", "-no-pie",
        *args.cpu_flags.split(), "-I" + str(args.rknn_include), "-I" + str(args.fftw_include),
        str(BOARD / "nvidia_sb_pcm.c"), str(args.fftw_static),
        "-L" + str(args.rknn_lib), "-lrknnrt", "-lm",
        "-Wl,-rpath,$ORIGIN/../lib", "-o", str(worker),
    ]
    subprocess.run(command, check=True)
    for name, source in files.items():
        dst = args.output / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists() or not dst.samefile(source):
            shutil.copy2(source, dst)
    names = sorted((*files, "bin/p2p_dut_node", "bin/nvidia_sb_pcm"))
    (args.output / "RUNTIME_SHA256SUMS").write_text(
        "".join(f"{sha(args.output / name)}  {name}\n" for name in names)
    )
    return {"nvidia_worker_sha256": sha(worker), "nvidia_command": command}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cc", default=os.environ.get("CC", "cc"))
    parser.add_argument("--ort-include", required=True, type=Path)
    parser.add_argument("--ort-lib", required=True, type=Path)
    parser.add_argument("--cpu-flags", default="")
    parser.add_argument("--rk3588-bundle", action="store_true")
    parser.add_argument("--rknn-include", type=Path)
    parser.add_argument("--rknn-lib", type=Path)
    parser.add_argument("--fftw-include", type=Path)
    parser.add_argument("--fftw-static", type=Path)
    args = parser.parse_args()
    for filename in (args.ort_include / "onnxruntime_c_api.h", args.ort_lib / "libonnxruntime.so"):
        if not filename.is_file():
            parser.error(f"Missing {filename}")
    files = bundle_inputs(args, parser) if args.rk3588_bundle else None
    (args.output / "bin").mkdir(parents=True, exist_ok=True)
    metadata = build_core(args)
    if files is not None:
        metadata.update(assemble(args, files))
    (args.output / "BUILD.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(metadata["binary_sha256"])


if __name__ == "__main__":
    main()
