"""Compile a model (--model; one block and the full model) with the own compiler and check it.

For each shape: compiles with every pass checked against the reference interpreter, compares
the output with PyTorch eager, and prints the pass statistics and the launch-ordered steps.

With --all-options, checks every combination of the optimization flags (Stage 6) on the
block instead, without the per-pass check, and prints one line per combination.

Usage:
    uv run scripts/4_own_compiler/check_own_compiler.py
    uv run scripts/4_own_compiler/check_own_compiler.py --scope block --shape 4x512 --source   # also print CUDA C
    uv run scripts/4_own_compiler/check_own_compiler.py --options none,+attention
    uv run scripts/4_own_compiler/check_own_compiler.py --all-options --shape 1x128 4x512
"""

import argparse
import sys

import torch


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gpt2", help="gpt2 | smollm2 | bert")
    parser.add_argument("--scope", choices=["block", "model", "both"], default="both")
    parser.add_argument("--shape", nargs="+", default=["1x128", "4x512"])
    parser.add_argument("--tol", type=float, default=1e-3)
    parser.add_argument("--source", action="store_true", help="print the generated CUDA C")
    parser.add_argument("--options", default="all", help="optimization flags, see fusion_lab/compiler/options.py")
    parser.add_argument("--all-options", action="store_true", help="check all 2^n flag combinations (block)")
    args = parser.parse_args()

    from fusion_lab import compiler
    from fusion_lab.compiler.options import Options
    from fusion_lab import models as model_registry
    from fusion_lab import precision

    torch.backends.cuda.matmul.allow_tf32 = False
    spec = model_registry.get(args.model)
    model = spec.load()

    def _inputs(scope, b, t):
        return spec.inputs(scope, b, t)

    # fp32: own vs eager, max |diff| <= --tol. bf16: own and eager (both bf16) against the fp32
    # model, own's error at most precision.BF16_FACTOR times eager's.
    model32 = spec._build("manual").cuda().eval() if precision.BF16 else None

    def check(c, module, x, scope):
        with torch.no_grad():
            out, eager = c(x), module(x)
            if model32 is None:
                diff = float((out - eager).abs().max())
                return diff <= args.tol, f"max |own - eager| = {diff:.2e}", diff
            m32 = model32 if scope == "model" else spec.block(model32)
            ref = m32(x.float() if x.is_floating_point() else x)
            err, err0 = float((out.float() - ref).abs().max()), float((eager.float() - ref).abs().max())
            passed, bound = precision.judge(err, err0)
            return passed, f"bf16 error vs fp32: own {err:.2e}, eager {err0:.2e} (bound {bound:.2e})", err
    ok = True
    if args.all_options:
        import itertools
        names = Options.names()
        module = spec.block(model)
        for shape in args.shape:
            b, t = (int(v) for v in shape.split("x"))
            x = precision.torch_input(_inputs("block", b, t))
            for bits in itertools.product([False, True], repeat=len(names)):
                opts = Options(*bits)
                c = compiler.compile(module, (x,), options=opts)
                passed, _, diff = check(c, module, x, "block")
                ok &= passed
                print(f"[{'OK' if passed else 'FAIL'}] {shape} {''.join('x' if v else '.' for v in bits)} "
                      f"steps={len(c.executable.steps):>2} diff={diff:.1e}  {opts.spec()}", flush=True)
        print(f"flags: {' '.join(names)}")
        print("\nall OK" if ok else "\nFAILED")
        return 0 if ok else 1
    for scope in (["block", "model"] if args.scope == "both" else [args.scope]):
        module = model if scope == "model" else spec.block(model)
        for shape in args.shape:
            b, t = (int(v) for v in shape.split("x"))
            x = precision.torch_input(_inputs(scope, b, t))
            c = compiler.compile(module, (x,), check=True, options=args.options)
            passed, text, _ = check(c, module, x, scope)
            ok &= passed
            print(f"\n[{'OK' if passed else 'FAIL'}] {scope} {shape}: {text}   "
                  + "  ".join(f"{k} {v:.2f}s" for k, v in c.timings.items()))
            for st in c.pass_stats:
                print("   ", {k: v for k, v in st.items()})
            if scope == "block":
                for k in c.kernel_list():
                    extra = f"{k['outputs']} out, {k['reductions']} red" if "outputs" in k else ""
                    print(f"    {k['name']:<32} {k['kind']:<18} {str(k['shape']):<20} {extra}")
            if args.source:
                print(c.executable.source)
    print("\nall OK" if ok else "\nFAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
