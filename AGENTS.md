# VFE_3.0 repository instructions

This is the active gauge-theoretic VFE transformer codebase (import package `vfe3`). It succeeded `V3_Transformer`, which is retired; do not edit or run anything there. Follow the user's global instructions. The README is the reference for architecture, configuration, and entrypoints.

## Running and testing

- Entrypoints are click-to-run: edit the configuration dictionary at the top of the script (`train_vfe3.py`, `ablation.py`, `scaling.py`, `make_figures.py`) and run it directly. There is no CLI configuration. The dictionaries hold the user's live settings; do not change them unless asked.
- Torch work uses `C:/anaconda/python.exe` (`$CUDA_PYTHON`, name historical). The development machine has no NVIDIA GPU (since 2026-12-09), so this interpreter's cu128 torch also runs on CPU; bare `python` has a CPU-only torch with a different package set.
- The CPU lanes run through `run_cpu_tests.py`, which sets `VFE3_TEST_DEVICE=cpu`, hides CUDA, pins one thread per worker, and runs workers in parallel. For focused checks, run the relevant files under `tests/` directly.
- GPU tests need a CUDA device plus `VFE3_TEST_DEVICE=cuda`; `check_gpu_tests.py` sets this up. They cannot run on the current machine: keep them and the CUDA code paths intact, and report GPU lanes as not run rather than passed.
- Tests take their configuration from `tests/profiles.py` (`test_config`, `tiny_config`, `config_values`), never from `vfe3/config.py` defaults. A new config field needs an explicit test baseline value there; `tests/test_config_isolation.py` reports omissions.

## Conventions

- Keep checkpoint parameter names and the `vfe3` import package stable; saved runs depend on them.
- Real-corpus loaders are cache-only and never substitute synthetic data for a missing corpus.
- Record each day's changes in `docs/<date>.md`. `docs/` is gitignored: these and the other records there stay local and are not committed.
