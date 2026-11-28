"""Optimization flags of the own compiler (Stage 6 ablations). All on by default.

  horizontal       independent pointwise kernels with the same inputs (q, k, v copies) merged
                   into one launch
  row_absorb       a same-shape value that only feeds a row reduction (the residual add before
                   LayerNorm) computed and stored inside the row kernel
  transposed_copy  the kᵀ operand copied in source order and handed to cuBLAS transposed,
                   instead of copied in operand order with uncoalesced reads
  view_index       per-dimension index arithmetic through views, instead of unravelling every
                   view's linear address with / and %
  register_carry   row-kernel values computed in one phase kept in registers for the next
                   ones, instead of recomputed from the prefetched loads
  row_block        row-kernel block sized for about 4 elements per thread, instead of one
                   thread per element
  epilogue         matmul bias (and a following tanh-GELU) applied by the BLAS library
                   (torch.addmm / _addmm_activation, cuBLASLt epilogues), not by a kernel
  attention        q·kᵀ, scale, causal mask, softmax and att·v in one kernel; scores never
                   stored, output written in the layout c_proj reads

Spec strings for scripts: "all", "none", or a comma list applied left to right, e.g.
"none,+attention" or "-epilogue,-attention".
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace


@dataclass(frozen=True)
class Options:
    horizontal: bool = True
    row_absorb: bool = True
    transposed_copy: bool = True
    view_index: bool = True
    register_carry: bool = True
    row_block: bool = True
    epilogue: bool = True
    attention: bool = True

    @classmethod
    def names(cls) -> list[str]:
        return [f.name for f in fields(cls)]

    @classmethod
    def parse(cls, spec: str | None) -> "Options":
        o = cls()
        for tok in (spec or "all").replace(" ", "").split(","):
            if not tok:
                continue
            if tok in ("all", "none"):
                o = cls(**{n: tok == "all" for n in cls.names()})
            elif tok[0] in "+-" and tok[1:] in cls.names():
                o = replace(o, **{tok[1:]: tok[0] == "+"})
            else:
                raise ValueError(f"bad option {tok!r}; flags: {', '.join(cls.names())}")
        return o

    @classmethod
    def of(cls, enabled) -> "Options":
        enabled = set(enabled)
        unknown = enabled - set(cls.names())
        if unknown:
            raise ValueError(f"unknown flags {sorted(unknown)}")
        return cls(**{n: n in enabled for n in cls.names()})

    def enabled(self) -> list[str]:
        return [n for n, v in asdict(self).items() if v]

    def spec(self) -> str:
        return "none," + ",".join("+" + n for n in self.enabled()) if self.enabled() != self.names() else "all"
