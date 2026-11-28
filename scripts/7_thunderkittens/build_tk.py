"""Build the ThunderKittens kernel library of the own compiler's TK backend (Stage 7).

    uv run scripts/7_thunderkittens/build_tk.py                # build build/tk/libfl_tk_sm90a.so
    uv run scripts/7_thunderkittens/build_tk.py --check        # only compile, no library (syntax/template check)
    NVCC=/usr/local/cuda-12.9/bin/nvcc uv run scripts/7_thunderkittens/build_tk.py
    uv run scripts/7_thunderkittens/build_tk.py --ensure       # on the target: keep a shipped build if it
                                                               # loads here, else rebuild with the local nvcc

Cross-compiles fusion_lab/compiler/tk/kernels.cu for sm_90a (H100) with nvcc, which needs no
H100: build locally, ship build/tk/ with the code (scripts/remote/gcp_h100.sh does), run there.
ThunderKittens is header-only; it is cloned at a pinned commit into third_party/ (git-ignored).

The library has a C API and links the CUDA and C++ runtimes statically, so it doesn't depend on
the PyTorch build or the host compiler. What it needs, recorded in build.json: the glibc of the
build host's static C++ runtime (e.g. 2.38 from Ubuntu 25.10: run on Ubuntu 24.04+) and a driver
for its CUDA major version (CUDA 13 builds need a 580+ driver). It does depend on the GPU driver: a library built with CUDA 12.x runs on any
driver for 12.x; a CUDA 13 build needs a 580+ driver. build.json records the toolkit, and the
source hash that fusion_lab/compiler/tk checks before loading (a stale build is refused).

nvcc: $NVCC, else nvcc on PATH, else /usr/local/cuda/bin/nvcc. ThunderKittens needs CUDA 12.8+
and C++20 (a GCC 11+ host compiler).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

TK_REPO = "https://github.com/HazyResearch/ThunderKittens.git"
TK_COMMIT = "67845f5fa48d05343dbbc1ba1403f11061f08d2d"     # main, 2026-09-12
TK_DIR = ROOT / "third_party" / "ThunderKittens"
SOURCE = ROOT / "fusion_lab" / "compiler" / "tk" / "kernels.cu"
OUT_DIR = ROOT / "build" / "tk"
LIB = OUT_DIR / "libfl_tk_sm90a.so"

FLAGS = [
    "-std=c++20", "-O3", "--use_fast_math", "-DNDEBUG", "-DKITTENS_SM90",
    "-gencode", "arch=compute_90a,code=sm_90a",
    "--expt-extended-lambda", "--expt-relaxed-constexpr",
    "-Xcompiler=-fPIC", "-Xcompiler=-Wno-psabi", "-Xcompiler=-fno-strict-aliasing",
    "-Xptxas=--warn-on-spills", "-lineinfo",
]


def find_nvcc() -> str:
    for cand in (os.environ.get("NVCC"), shutil.which("nvcc"), "/usr/local/cuda/bin/nvcc"):
        if cand and Path(cand).exists():
            return cand
    sys.exit("nvcc not found: set NVCC, or install a CUDA 12.8+ toolkit")


def nvcc_version(nvcc: str) -> tuple[int, int, str]:
    out = subprocess.run([nvcc, "--version"], capture_output=True, text=True, check=True).stdout
    m = re.search(r"release (\d+)\.(\d+)", out)
    if not m:
        sys.exit(f"can't read the CUDA version from `{nvcc} --version`:\n{out}")
    return int(m.group(1)), int(m.group(2)), out.strip().splitlines()[-1]


def ensure_tk() -> None:
    if not (TK_DIR / ".git").exists():
        TK_DIR.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "-q", TK_REPO, str(TK_DIR)], check=True)
    head = subprocess.run(["git", "-C", str(TK_DIR), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if head != TK_COMMIT:
        subprocess.run(["git", "-C", str(TK_DIR), "fetch", "-q", "origin", TK_COMMIT], check=False)
        subprocess.run(["git", "-C", str(TK_DIR), "checkout", "-q", TK_COMMIT], check=True)


def glibc_needed(lib: Path) -> str:
    out = subprocess.run(["objdump", "-T", str(lib)], capture_output=True, text=True).stdout
    vs = {tuple(int(x) for x in m.split(".")) for m in re.findall(r"GLIBC_(\d+\.\d+(?:\.\d+)?)", out)}
    return ".".join(map(str, max(vs))) if vs else "?"


def loads_here() -> tuple[bool, str]:
    """Does the existing build load and fit this machine's driver?"""
    import ctypes

    from fusion_lab.compiler import tk
    if not LIB.exists() or tk.build_info() is None:
        return False, "no build"
    if tk.build_info().get("source_sha256") != tk.source_hash():
        return False, "stale build (kernels.cu changed)"
    try:
        built = ctypes.CDLL(str(LIB)).fl_tk_cuda_version()
        drv = ctypes.c_int()
        ctypes.CDLL("libcuda.so.1").cuDriverGetVersion(ctypes.byref(drv))
    except OSError as e:
        return False, f"does not load: {e}"
    if drv.value // 1000 < built // 1000:
        return False, f"built with CUDA {built // 1000}.{built % 1000 // 10}, driver supports {drv.value // 1000}.{drv.value % 1000 // 10}"
    return True, f"CUDA {built // 1000}.{built % 1000 // 10} build, driver {drv.value // 1000}.{drv.value % 1000 // 10}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="compile only (no library): a syntax and template check")
    ap.add_argument("--ensure", action="store_true", help="keep an existing build that loads here, else build")
    ap.add_argument("-j", "--threads", type=int, default=0, help="nvcc --threads (0: all cores)")
    args = ap.parse_args()

    from fusion_lab.compiler import tk

    if args.ensure:
        ok, why = loads_here()
        print(f"existing build: {why}")
        if ok:
            return 0
    nvcc = find_nvcc()
    major, minor, line = nvcc_version(nvcc)
    if (major, minor) < (12, 8):
        sys.exit(f"{nvcc}: CUDA {major}.{minor}; ThunderKittens needs 12.8+")
    ensure_tk()
    # nvcc's own include and library dirs (pip-installed toolkits keep them next to bin/).
    home = Path(nvcc).resolve().parent.parent
    inc = [f"-I{TK_DIR / 'include'}", f"-I{TK_DIR / 'prototype'}", f"-I{home / 'include'}"]
    # libcuda (the driver API, for TMA descriptors): the toolkit's link stub, or the driver itself.
    cands = (home / "lib64", home / "lib", home / "lib64" / "stubs", home / "lib" / "stubs",
             Path("/usr/local/cuda/lib64/stubs"), Path("/usr/lib/wsl/lib"), Path("/usr/lib/x86_64-linux-gnu"))
    libdirs = [f"-L{d}" for d in cands if d.exists()]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.check:
        cmd = [nvcc, *FLAGS, *inc, "-c", str(SOURCE), "-o", str(OUT_DIR / "kernels.o"), f"--threads={args.threads}"]
    else:
        # Static CUDA runtime and C++ runtime: the library then needs only libcuda and a glibc
        # 2.34+ (Ubuntu 22.04), whichever host compiler built it.
        cmd = [nvcc, *FLAGS, *inc, "-shared", "-cudart", "static", "-Xcompiler=-static-libstdc++",
               "-Xcompiler=-static-libgcc", str(SOURCE), "-o", str(LIB), *libdirs, "-lcuda", f"--threads={args.threads}"]
    print(f"{line}\n{' '.join(cmd)}", flush=True)
    t0 = time.perf_counter()
    r = subprocess.run(cmd)
    if r.returncode != 0:
        return r.returncode
    secs = time.perf_counter() - t0
    if args.check:
        print(f"compiled in {secs:.0f} s (check only, no library)")
        return 0
    info = {"library": LIB.name, "source": str(SOURCE.relative_to(ROOT)), "source_sha256": tk.source_hash(),
            "thunderkittens_commit": TK_COMMIT, "cuda": f"{major}.{minor}", "nvcc": line, "arch": "sm_90a",
            "glibc_needed": glibc_needed(LIB),
            "build_s": round(secs, 1), "built_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
            "host": platform.platform()}
    (OUT_DIR / "build.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"wrote {LIB} ({LIB.stat().st_size / 1e6:.1f} MB) in {secs:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
