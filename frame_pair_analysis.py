r"""Click-to-run: the round-trip map of trained non-group frame pairs, by token type. Tables only, no training.

Edit ``CONFIG`` below and run ``python frame_pair_analysis.py``; there is no command-line configuration.

A non-group ``frame_parameterization`` (``nongroup_affine_pair``, ``nongroup_affine_signed``,
``nongroup_lowrank_pair``) gives each token type :math:`v` a write block :math:`A_v` and a read block :math:`B_v` per
head, with no constraint :math:`B_v = A_v^{-1}`. The only part of the pair that a change of frame
:math:`(A_v, B_v)\mapsto(gA_v, B_vg^{-1})` leaves unchanged is

.. math::
    \Gamma_v = B_vA_v ,

and with :math:`B_v` invertible the model is a group-valued frame :math:`U_v = B_v^{-1}` whose receiver applies
:math:`\Gamma_v\widetilde O_h` in place of :math:`\widetilde O_h`. For each listed run the script multiplies the stored
tables of a checkpoint and reports per head the size and spectrum of :math:`\Gamma_v - I`, the conditioning of the read
map, the share of :math:`\Gamma_v - I` that varies with the token type, and how :math:`\Gamma_v` relates to the
reference covariance :math:`C_v = B_v\Sigma_vB_v^\top` of that type's layer-0 belief, beside the same fit with the
write maps swapped among the types and with the covariances permuted among them. Compare with the swapped-write figure,
since :math:`C_v` is built through the same :math:`B_v` as :math:`\Gamma_v` (:mod:`vfe3.posthoc.frame_pairs`). A run
with group-valued frames has
:math:`\Gamma_v = I` and is reported as not applicable.

Reports go to ``vfe3_runs/frame_pairs/<run>.json`` with the per-type arrays in ``<run>.npz``; no run artifact is
modified. ``min_count`` keeps the token types seen at least that often in the run's training stream, which needs the
token cache of the run's corpus; ``None`` summarizes every type and reads no corpus. Rows of rare types stay near
their initialization, so a summary over every type mostly describes untrained rows.

Cost: no forward pass and no GPU. The work is a few small eigenvalue and singular-value problems per token type and
head, on the CPU in float64. One batch of 2,048 types at four heads of width 32 took about 5 s on four threads
(timed on random blocks, not on a checkpoint), which extrapolates to two to three minutes for a 50,000-type
vocabulary and about a quarter of an hour for a word-level vocabulary of 270,000 types.
"""

import os

CONFIG = {
    "runs": (),                                      # run directories holding best_model.pt or final_model.pt
    "checkpoint":                 None,              # None -> best_model.pt, else final_model.pt; or a file name
    "min_count":                  100,               # training occurrences a type needs; None -> every type, no corpus
    "top_n":                      20,                # token types listed with the largest and smallest |Gamma - I|
    "token_strings":              True,              # decode the listed types with the run's vocabulary when it loads
    "seed":                       0,                 # of the permutation control
    "chunk_rows":                 2048,              # token types per batch of linear algebra
    "threads":                    4,                 # CPU threads
    "allow_stream_mismatch":      False,
    "drop_unknown_config_fields": True,
    "cache_dir":                  None,              # None -> ~/.cache/tokenized_cache (the runs' loaders)
    "out_dir":                    None,              # None -> vfe3_runs/frame_pairs beside this file
}

_THREADS = int(CONFIG["threads"])
for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                  "VECLIB_MAXIMUM_THREADS"):
    os.environ[_variable] = str(_THREADS)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


def main() -> None:
    from pathlib import Path

    import torch

    from vfe3.posthoc.frame_pairs import run_checkpoint_frame_pairs, summary_table
    from vfe3.posthoc.interventions import NotApplicable

    if not CONFIG["runs"]:
        raise ValueError("set CONFIG['runs'] to the trained non-group run directories")
    torch.set_num_threads(_THREADS)
    out_dir = Path(CONFIG["out_dir"]) if CONFIG["out_dir"] else \
        Path(__file__).resolve().parent / "vfe3_runs" / "frame_pairs"
    for run in CONFIG["runs"]:
        run_dir = Path(run)
        try:
            report = run_checkpoint_frame_pairs(
                run_dir, checkpoint=CONFIG["checkpoint"], min_count=CONFIG["min_count"], top_n=CONFIG["top_n"],
                seed=CONFIG["seed"], chunk_rows=CONFIG["chunk_rows"], token_strings=CONFIG["token_strings"],
                allow_stream_mismatch=CONFIG["allow_stream_mismatch"],
                drop_unknown_config_fields=CONFIG["drop_unknown_config_fields"], cache_dir=CONFIG["cache_dir"],
                out_path=out_dir / f"{run_dir.name}.json", log=lambda message: print(message, flush=True))
        except NotApplicable as exc:
            print(f"\n{run_dir.name}: not applicable ({exc})")
            continue
        print("\n" + summary_table(report))
        for note in report["notes"]:
            print(f"  note: {note}")
        print(f"  {report['out_path']}\n  {report['arrays_path']}")


if __name__ == "__main__":
    main()
