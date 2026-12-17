# Notes for coding agents

- Everything in the repo (code, docs, commit messages) is in English.
- Python is managed with uv: `uv sync`, `uv run <script>`. Tests are CPU-only: `uv run pytest`.
- GPU work runs in WSL2 (Ubuntu) on a GTX 1660 Ti (Turing, sm_75, 6 GB, no tensor cores).
  Nsight Systems records no GPU activity under WSL2; use CUPTI / Nsight Compute as the pipeline does.
- Numbers in docs come from the pipeline (`scripts/3_pipeline/`), not typed by hand.
- Commit author: `Valerii <vmakieienko@users.noreply.github.com>`.
- Current work: Stage 8, verified kernel optimization. Start with
  [docs/8_verified_optimization/plan.md](docs/8_verified_optimization/plan.md).
