"""Dump what each compiler generated for one GPT-2 block or the full model.

For one fixed input shape, writes to results/adhoc/dumps/<scope>_<B>x<T>/ (or --out):

  xla_hlo_before.txt        HLO as JAX hands it to XLA (before optimization)
  xla_hlo_optimized.txt     optimized, scheduled HLO: one fusion / custom-call per kernel
  inductor_output_code.py   Inductor's generated code: Triton kernels + the call() wrapper
  kernels.md                launch-ordered kernel list for both compilers, each kernel
                            tagged with the model operations it computes

--compiler restricts the run to one compiler; --json also writes the kernel lists as JSON.

Model operations come from jax.named_scope tags in fusion_lab/models/gpt2_jax.py (XLA) and
from Inductor's "Source Nodes" comments (FX node names from fusion_lab/models/gpt2.py).

Usage:
    uv run scripts/2_fusion_analysis/dump_kernels.py --scope block --shape 1x128
    uv run scripts/2_fusion_analysis/dump_kernels.py --scope model --shape 4x512 --xla-dump-dir /tmp/xla
    uv run scripts/2_fusion_analysis/dump_kernels.py --compiler xla --json results/adhoc/kernels_xla.json
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("TORCHINDUCTOR_FORCE_DISABLE_CACHES", "1")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gpt2", help="gpt2 | smollm2 | bert")
    parser.add_argument("--scope", choices=["block", "model"], default="block")
    parser.add_argument("--shape", default="1x128", help="BATCHxSEQ")
    parser.add_argument("--out", type=Path, default=Path("results/adhoc/dumps"))
    parser.add_argument("--compiler", choices=["both", "inductor", "xla", "own", "torchax"], default="both")
    parser.add_argument("--json", type=Path, default=None, help="also write the kernel lists as JSON")
    parser.add_argument("--xla-dump-dir", type=Path, default=None,
                        help="also pass --xla_dump_to (buffer assignment, per-pass dumps)")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# XLA: optimized HLO -> kernel list
# ---------------------------------------------------------------------------

_INSTR = re.compile(r"^\s*(ROOT )?%(\S+) = (.+?) (fusion|custom-call)\((.*)$")
_OP_NAME = re.compile(r'op_name="([^"]*)"')
_CALLS = re.compile(r"calls=%([\w.\-]+)")
_KIND = re.compile(r"kind=(k\w+)")
_TARGET = re.compile(r'custom_call_target="([^"]+)"')


def _computations(hlo: str) -> dict[str, list[str]]:
    comps, name, body = {}, None, []
    for line in hlo.splitlines():
        m = re.match(r"^(ENTRY )?%([\w.\-]+) .*\{\s*$", line)
        if m:
            name, body = ("ENTRY" if m.group(1) else m.group(2)), []
        elif line.startswith("}") and name:
            comps[name] = body
            name = None
        elif name:
            body.append(line)
    return comps


def _scope(op_name: str) -> str:
    """'jit(<lambda>)/h0/attn/softmax/reduce_max' -> 'h0/attn/softmax: reduce_max'."""
    parts = [p for p in op_name.split("/") if not p.startswith("jit(")]
    if not parts:
        return ""
    *path, prim = parts
    return f"{'/'.join(path)}: {prim}" if path else prim


def _scopes(op_name: str) -> list[str]:
    # XLA joins the op_names of merged instructions with ';'.
    return [s for part in op_name.split(";") if (s := _scope(part))]


def _shape(shape: str) -> str:
    """'(f32[128,2304]{0,1}, s8[4194304]{0})' -> 'f32[128,2304]' (drop cuBLAS workspace)."""
    return re.sub(r"\{[^}]*\}", "", shape).strip("()").split(", ")[0]


def _ops_in(comp: str, comps: dict, seen=None) -> list[str]:
    seen = seen if seen is not None else set()
    ops = []
    for line in comps.get(comp, []):
        m = _OP_NAME.search(line)
        for s in (_scopes(m.group(1)) if m else []):
            if s not in ops:
                ops.append(s)
        c = _CALLS.search(line)
        if c and c.group(1) not in seen:
            seen.add(c.group(1))
            ops += [o for o in _ops_in(c.group(1), comps, seen) if o not in ops]
    return ops


def xla_kernels(hlo: str) -> list[dict]:
    comps = _computations(hlo)
    kernels = []
    for line in comps["ENTRY"]:
        m = _INSTR.match(line)
        if not m:
            continue
        name, shape, op = m.group(2), m.group(3), m.group(4)
        if op == "custom-call":
            kind = _TARGET.search(line).group(1).replace("__cublas$lt$matmul", "cuBLASLt matmul")
            om = _OP_NAME.search(line)
            ops = _scopes(om.group(1)) if om else []
        else:
            kind = _KIND.search(line).group(1)
            calls = _CALLS.search(line).group(1)
            ops = _ops_in(calls, comps)
            # Fusions wrapping a cuBLAS call (e.g. dynamic_slice_fusion) are matmuls too.
            if any("__cublas" in l for l in comps.get(calls, [])):
                kind += " (cuBLASLt matmul inside)"
        kernels.append({"name": name, "kind": kind, "shape": _shape(shape), "ops": ops})
    return kernels


# ---------------------------------------------------------------------------
# Inductor: output code -> kernel list
# ---------------------------------------------------------------------------

_SOURCE = re.compile(r"# Topologically Sorted Source Nodes: \[(.*?)\], Original ATen: \[(.*?)\]")
_LAUNCH = re.compile(r"^\s*(?:(\w+)\.run\(|(extern_kernels\.\w+)\(|(torch\.ops\.[\w.]+)\()")


def inductor_kernels(code: str) -> list[dict]:
    kernels, source = [], None
    in_call = False
    for line in code.splitlines():
        if re.match(r"^\s*def call\(", line):
            in_call = True
            continue
        if not in_call:
            continue
        if (m := _SOURCE.search(line)):
            source = (m.group(1), m.group(2))
            continue
        if (m := _LAUNCH.match(line)):
            name = m.group(1) or m.group(2) or m.group(3)
            nodes, aten = source or ("", "")
            kernels.append({"name": name,
                            "kind": "Triton" if m.group(1) else "library call",
                            "nodes": nodes, "aten": aten})
            source = None
    return kernels


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def kernels_md(title: str, xla: list[dict], ind: list[dict]) -> str:
    out = [f"# Kernels: {title}", "",
           "Launch order as scheduled by each compiler. Generated by `scripts/2_fusion_analysis/dump_kernels.py`.",
           "",
           "Counts here are compiler-level launches. The profiler count in bench.py results can be",
           "higher: a cuBLASLt matmul with a bias/residual epilogue may launch a second kernel",
           "(`cublasLt::epilogue::impl::globalKernel`), and a plain copy of an input shows up as a memcpy.",
           "",
           ]
    if xla is not None:
        out += [f"## XLA ({len(xla)} kernels)", "",
                "| # | kernel | kind | output shape | model ops (named scope: primitive) |",
                "|--:|---|---|---|---|"]
        for i, k in enumerate(xla):
            out.append(f"| {i} | `{k['name']}` | {k['kind']} | `{k['shape']}` | {'<br>'.join(k['ops'])} |")
        out.append("")
    if ind is not None:
        out += [f"## Inductor ({len(ind)} kernels)", "",
                "| # | kernel | kind | FX source nodes | ATen ops |", "|--:|---|---|---|---|"]
        for i, k in enumerate(ind):
            out.append(f"| {i} | `{k['name']}` | {k['kind']} | {k['nodes']} | {k['aten']} |")
    out.append("")
    return "\n".join(out)


def main() -> int:
    args = parse_args()
    if args.xla_dump_dir:
        os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") +
                                   f" --xla_dump_to={args.xla_dump_dir} --xla_dump_hlo_as_text")

    import jax
    import jax.numpy as jnp
    import numpy as np
    import torch
    from torch._inductor.utils import run_and_get_code

    from fusion_lab.models import gpt2_jax as jax_gpt2
    from fusion_lab import precision
    from fusion_lab.bench import _inputs
    from fusion_lab import models as model_registry
    from fusion_lab.config import GPT2_SMALL

    spec = model_registry.get(args.model)
    if args.compiler in ("both", "xla") and not spec.has_jax_port:
        sys.exit(f"{spec.name} has no JAX port: use --compiler torchax for XLA")

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    jax.config.update("jax_default_matmul_precision", "highest")

    batch, seq = (int(v) for v in args.shape.lower().split("x"))
    out_dir = args.out / f"{args.scope}_{batch}x{seq}"
    out_dir.mkdir(parents=True, exist_ok=True)
    x_np = _inputs(args.scope, batch, seq, model=args.model)

    xla = ind = None
    if args.compiler in ("both", "inductor"):
        model = spec.load()
        module = model if args.scope == "model" else spec.block(model)
        with torch.no_grad():
            _, codes = run_and_get_code(torch.compile(module, dynamic=False), precision.torch_input(x_np))
        code = "\n\n# ==== next generated module ====\n\n".join(codes)
        (out_dir / "inductor_output_code.py").write_text(code)
        ind = inductor_kernels(code)
        del model, module
        torch.cuda.empty_cache()

    if args.compiler in ("both", "xla"):
        params = jax_gpt2.load_params()
        if args.scope == "model":
            fn, p, x = (lambda p, x: jax_gpt2.forward(p, x, GPT2_SMALL)), params, precision.jax_input(x_np)
        else:
            fn, p, x = (lambda p, x: jax_gpt2._block(x, p, GPT2_SMALL)), params["blocks"][0], precision.jax_input(x_np)
        lowered = jax.jit(fn).lower(p, x)
        (out_dir / "xla_hlo_before.txt").write_text(lowered.as_text(dialect="hlo"))
        hlo = lowered.compile().as_text()
        (out_dir / "xla_hlo_optimized.txt").write_text(hlo)
        xla = xla_kernels(hlo)

    tx = None
    if args.compiler == "torchax":
        from fusion_lab.models.gpt2_torchax import torchax_function
        model = spec.load()
        module = model if args.scope == "model" else spec.block(model)
        fn, states = torchax_function(module)
        x = precision.jax_input(x_np)
        lowered = fn.lower(states, x)
        (out_dir / "torchax_hlo_before.txt").write_text(lowered.as_text(dialect="hlo"))
        hlo = lowered.compile().as_text()
        (out_dir / "torchax_hlo_optimized.txt").write_text(hlo)
        tx = xla_kernels(hlo)

    own = None
    if args.compiler == "own":
        from fusion_lab import compiler
        model = spec.load()
        module = model if args.scope == "model" else spec.block(model)
        c = compiler.compile(module, (precision.torch_input(x_np),))
        (out_dir / "own_source.cu").write_text(c.executable.source)
        own = c.kernel_list()
        lines = [f"# Kernels: own compiler, {args.scope}, batch={batch}, seq={seq}", "",
                 "| # | step | kind | shape | model ops |", "|--:|---|---|---|---|"]
        lines += [f"| {i} | `{k['name']}` | {k['kind']} | `{k['shape']}` | {'<br>'.join(k['ops'])} |" for i, k in enumerate(own)]
        (out_dir / "kernels_own.md").write_text("\n".join(lines) + "\n")
    elif tx is None:
        (out_dir / "kernels.md").write_text(kernels_md(f"{args.scope}, batch={batch}, seq={seq}", xla, ind))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({"scope": args.scope, "batch": batch, "seq": seq,
                                         **({"xla": xla} if xla is not None else {}),
                                         **({"inductor": ind} if ind is not None else {}),
                                         **({"own": own} if own is not None else {}),
                                         **({"torchax": tx} if tx is not None else {})}, indent=2))
    counts = ", ".join(f"{n}: {len(k)} kernels" for n, k in (("XLA", xla), ("Inductor", ind), ("own", own), ("torchax", tx)) if k is not None)
    print(f"wrote {out_dir}/  ({counts})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
