"""ThunderKittens backend of the own compiler (Stage 7): Hopper GEMMs with fused epilogues and
fused attention, from a prebuilt library (kernels.cu, built by scripts/7_thunderkittens/build_tk.py).

    compiler.compile(module, (x,), backend="tk")

The compiler keeps every fusion decision; TK only replaces the lowest layer of two step kinds:

  mm         bf16 matmul, operands read in place: C = A . B (+ bias) (GELU, tanh or erf form)
             on wgmma tensor cores with TMA loads. A matmul TK cannot tile (shape not a
             multiple of the tile, e.g. GPT-2's 50257-wide vocabulary projection) stays on
             cuBLAS through PyTorch, as with the CUDA C backend.
  attention  the fused attention node, head dim 64: TK's flash-attention forward, q, k and v
             read in place through their strides (packed qkv, or head-major after rotary).

Pointwise and row kernels stay CUDA C (NVRTC). Every step TK declines falls back the same way.

The library is a plain shared object with a C API (no PyTorch ABI) and the CUDA runtime linked
statically, so one build runs with any PyTorch version; it only needs the GPU driver. It is
built for sm_90a (H100), which can't run on other GPUs: available() says why not.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
SOURCE = Path(__file__).with_name("kernels.cu")
BUILD_DIR = ROOT / "build" / "tk"
LIB_NAME = "libfl_tk_sm90a.so"

EPILOGUE = {None: 0, "bias": 1, "gelu": 2, "gelu_erf": 3}
BLOCK_N = (192, 128, 64)
SM_COUNT_HOPPER = 132

_lib = None


def lib_path() -> Path:
    return Path(os.environ.get("FUSION_LAB_TK_LIB", BUILD_DIR / LIB_NAME))


def source_hash() -> str:
    return hashlib.sha256(SOURCE.read_bytes()).hexdigest()[:16]


def build_info() -> dict | None:
    p = lib_path().with_name("build.json")
    return json.loads(p.read_text()) if p.exists() else None


def available() -> tuple[bool, str]:
    """(usable, reason). Needs an sm_90 GPU and a library built from the current kernels.cu."""
    if not torch.cuda.is_available():
        return False, "no CUDA GPU"
    cap = torch.cuda.get_device_capability()
    if cap != (9, 0):
        return False, f"ThunderKittens kernels are built for sm_90a (H100); this GPU is sm_{cap[0]}{cap[1]}"
    if not lib_path().exists():
        return False, f"{lib_path()} not built: uv run scripts/7_thunderkittens/build_tk.py"
    info = build_info()
    if info is None or info.get("source_sha256") != source_hash():
        return False, f"{lib_path()} is stale (built from another kernels.cu): rebuild with build_tk.py"
    return True, "ok"


def load():
    global _lib
    if _lib is None:
        ok, why = available()
        if not ok:
            raise RuntimeError(why)
        L = ctypes.CDLL(str(lib_path()))
        vp, i, f = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
        L.fl_tk_gemm_plan.argtypes = [ctypes.POINTER(vp), vp, vp, vp, vp, i, i, i, i, i, i]
        L.fl_tk_attention_plan.argtypes = [ctypes.POINTER(vp), vp, vp, vp, vp, i, i, i, i, i, f,
                                           ctypes.POINTER(i)]
        L.fl_tk_launch.argtypes = [vp, vp]
        L.fl_tk_free.argtypes = [vp]
        L.fl_tk_last_error.restype = ctypes.c_char_p
        _lib = L
    return _lib


class Plan:
    """A prepared TK launch: fixed pointers and shapes, one kernel launch per call."""

    def __init__(self, handle: ctypes.c_void_p, name: str):
        self.handle, self.name = handle, name

    def launch(self, stream: int) -> None:
        if load().fl_tk_launch(self.handle, ctypes.c_void_p(stream)) != 0:
            raise RuntimeError(f"TK {self.name}: {load().fl_tk_last_error().decode()}")

    def __del__(self):
        if _lib is not None and self.handle:
            _lib.fl_tk_free(self.handle)
            self.handle = None


def _check(code: int, what: str) -> None:
    if code != 0:
        raise RuntimeError(f"TK {what}: {load().fl_tk_last_error().decode()}")


# ---------------------------------------------------------------------------
# GEMM
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GemmSpec:
    M: int
    N: int
    K: int
    trans_b: bool         # B operand is an [N, K] row-major matrix (nn.Linear weight)
    epilogue: str | None  # None | "bias" | "gelu" | "gelu_erf"
    block_n: int

    @property
    def name(self) -> str:
        return f"tk_gemm_{self.M}x{self.N}x{self.K}{'_bt' if self.trans_b else ''}_{self.epilogue or 'none'}_bn{self.block_n}"


def gemm_spec(node, operands) -> GemmSpec | None:
    """Can TK run this mm step? operands: (base id, shape, strides, offset) of A, B and the
    optional bias, as the runtime reads them. None: leave it on cuBLAS."""
    if node.op != "mm" or node.dtype != torch.bfloat16:
        return None
    (_, ash, ast, aoff), (_, bsh, bst, boff), *bias = operands
    M, K = ash
    N = bsh[1]
    if tuple(ast) != (K, 1) or aoff % 8 or boff % 8:
        return None
    if tuple(bst) == (N, 1):
        trans_b = False
    elif tuple(bst) == (1, K):
        trans_b = True
    else:
        return None
    act = node.attrs.get("act")
    epi = act if act else ("bias" if bias else None)
    if bias and (tuple(bias[0][2]) != (1,) or bias[0][3] % 8):
        return None
    if M % 128 or K % 64:
        return None
    # Widest tile that divides N, unless that leaves the 132 SMs mostly idle.
    fits = [bn for bn in BLOCK_N if N % bn == 0]
    if not fits:
        return None
    block_n = next((bn for bn in fits if (M // 128) * (N // bn) >= SM_COUNT_HOPPER), fits[-1])
    return GemmSpec(M, N, K, trans_b, epi, block_n)


def gemm_plan(spec: GemmSpec, a: int, b: int, bias: int | None, c: int) -> Plan:
    h = ctypes.c_void_p()
    _check(load().fl_tk_gemm_plan(ctypes.byref(h), a, b, bias, c, spec.M, spec.N, spec.K,
                                  int(spec.trans_b), EPILOGUE[spec.epilogue], spec.block_n), spec.name)
    return Plan(h, spec.name)


# ---------------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AttentionSpec:
    B: int
    H: int
    HKV: int
    T: int
    causal: bool
    scale: float
    layout: tuple      # 4 x (depth, ld, db, dh, ch): q, k, v, o
    offsets: tuple     # element offsets of q, k, v, o into their base buffers

    @property
    def name(self) -> str:
        return f"tk_attention_{self.B}x{self.H}x{self.T}{'_causal' if self.causal else ''}{'_gqa' if self.HKV != self.H else ''}"


def _tk_layout(strides, off, B, heads, T):
    """(depth, ld, db, dh, ch) for a [B, heads, T, 64] tensor with element strides (sb, sh, st, 1)
    at `off`, in TK's (1, depth, T, ld) layout; None if it doesn't map. Two forms:
      token-major  [B, T, ..., heads*64 ...]: ld = st, depth = batch, heads are column tiles
      head-major   [B, heads, T, 64]:         ld = 64, depth = b*heads + head"""
    sb, sh, st, sd = strides
    if sd != 1 or off % 8 or st % 8:
        return None
    # A size-1 batch or head dim has stride 0 in the fit: any stride is consistent with it.
    if (B == 1 or sb == T * st) and (heads == 1 or (sh > 0 and sh % 64 == 0 and (heads - 1) * sh + 64 <= st)):
        return (B, st, 1, 0, sh // 64 if heads > 1 else 0)
    if st == 64 and (heads == 1 or sh == T * 64) and (B == 1 or sb == heads * T * 64):
        return (B * heads, 64, heads, 1, 0)
    return None


def attention_spec(node) -> AttentionSpec | None:
    if node.op != "attention" or node.dtype != torch.bfloat16:
        return None
    a = node.attrs
    B, H, T, D = a["B"], a["H"], a["T"], a["D"]
    if D != 64 or T % 128 or a.get("q_group", 1) != 1:
        return None
    G = a.get("k_group", 1)
    if a.get("v_group", 1) != G or H % G:
        return None
    HKV = H // G
    lay, offs = [], []
    for name, heads in (("q", H), ("k", HKV), ("v", HKV)):
        L = _tk_layout(a[f"{name}_strides"], a[f"{name}_offset"], B, heads, T)
        if L is None:
            return None
        lay.append(L)
        offs.append(a[f"{name}_offset"])
    osb, osh, ost = a["out_strides"]
    L = _tk_layout((osb, osh, ost, 1), 0, B, H, T)
    if L is None:
        return None
    lay.append(L)
    offs.append(0)
    return AttentionSpec(B, H, HKV, T, bool(a["causal"]), float(a["scale"]), tuple(lay), tuple(offs))


def attention_plan(spec: AttentionSpec, q: int, k: int, v: int, o: int) -> Plan:
    h = ctypes.c_void_p()
    flat = (ctypes.c_int * 20)(*[x for L in spec.layout for x in L])
    _check(load().fl_tk_attention_plan(ctypes.byref(h), q, k, v, o, spec.B, spec.H, spec.HKV, spec.T,
                                       int(spec.causal), spec.scale, flat), spec.name)
    return Plan(h, spec.name)
