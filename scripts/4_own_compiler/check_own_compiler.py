"""Compile GPT-2 (one block and the full model) with the own compiler and check it.

For each shape: compiles with every pass checked against the reference interpreter, compares
the output with PyTorch eager, and prints the pass statistics and the launch-ordered steps.

Usage:
    uv run scripts/4_own_compiler/check_own_compiler.py
    uv run scripts/4_own_compiler/check_own_compiler.py --scope block --shape 4x512 --source   # also print CUDA C
"""

import argparse
import sys

import torch


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scope", choices=["block", "model", "both"], default="both")
    parser.add_argument("--shape", nargs="+", default=["1x128", "4x512"])
    parser.add_argument("--tol", type=float, default=1e-3)
    parser.add_argument("--source", action="store_true", help="print the generated CUDA C")
    args = parser.parse_args()

    from fusion_lab import compiler
    from fusion_lab.bench import _inputs
    from fusion_lab.torch_gpt2 import GPT2

    torch.backends.cuda.matmul.allow_tf32 = False
    model = GPT2.from_pretrained("gpt2").cuda().eval()
    ok = True
    for scope in (["block", "model"] if args.scope == "both" else [args.scope]):
        module = model if scope == "model" else model.transformer.h[0]
        for shape in args.shape:
            b, t = (int(v) for v in shape.split("x"))
            x = torch.from_numpy(_inputs(scope, b, t)).cuda()
            c = compiler.compile(module, (x,), check=True)
            with torch.no_grad():
                diff = float((c(x) - module(x)).abs().max())
            passed = diff <= args.tol
            ok &= passed
            print(f"\n[{'OK' if passed else 'FAIL'}] {scope} {shape}: max |own - eager| = {diff:.2e}   "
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
