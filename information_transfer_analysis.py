r"""Click-to-run: which tokens pass the most information to later tokens in a trained model. No training.

Edit ``CONFIG`` below and run ``python information_transfer_analysis.py``; there is no command-line configuration.

The two measures are defined in :mod:`vfe3.posthoc.information_transfer`:

* attention edges: the Gaussian information a sender passes to each of the next ``edge_distance`` receivers'
  attention outputs, per layer, over ``edge_windows`` evaluation windows spread evenly over the split;
* substitution: what a token tells the model's next ``horizon`` predictions, against the other tokens the model
  would have expected in its place, at ``positions`` random positions with ``context`` tokens before each.

With ``compare`` set to two run folders it instead compares them (either family) on the same tokens, by context
length or by token substitution; see the keys below.

Cost on the CPU at K=192 with 8 layers and 4 threads: about 50 s per edge window at distance 16 and 2 s per
substitution position at 32 draws (27 minutes at the settings below). Reports go to
``vfe3_runs/information_transfer/``; no run artifact is modified. Finite draws bias the substitution values upward:
on the 25.12 run, 32 draws read 0.11 +- 0.05 nats above 256 draws at 24 positions (rank correlation 0.97).
"""

import os

CONFIG = {
    "runs": (                                        # run folders holding best_model.pt (vfe3_runs, $VFE3_RUN_ARCHIVE)
        "25.12_wikitext-103_K192_block_glk_mlp_s6",
    ),
    # None, or (first_run, second_run): then only the comparison of the two is run. The matched K=128 pair is
    # paper_arms/k128_paper_arms/base_protocol/evaluated/35.05_evaluated_s54_d54 and
    # paper_arms/k128_paper_arms/base_protocol/tf_matched_total/29.92_tf_matched_total_s54_d54.
    "compare":                    None,
    # "context": the loss of the same target tokens given 1 ... 256 preceding tokens, and the gap by distance band.
    # "substitution": at the same positions, how much of the gap comes from what each model gets from one token
    #     (about 70 minutes for 2000 positions of the K=128 pair at 8 threads).
    "compare_by":                 "context",
    "compare_positions":          2000,              # target tokens ("context") or measured tokens ("substitution")
    "compare_contexts":           (1, 2, 4, 8, 16, 32, 64, 128, 256),
    "compare_pivot":              8,                 # context at which the by-class split divides near from far
    "checkpoint":                 "best_model.pt",
    "split":                      "validation",
    "edge_windows":               16,                # 0 -> skip the attention-edge measure
    "edge_distance":              16,                # receivers after each sender
    "positions":                  400,               # 0 -> skip the substitution measure
    "context":                    64,                # tokens before the measured one
    "horizon":                    8,                 # predictions after it
    "substitutes":                32,                # draws from the model's own prediction; None -> all of V
    "batch_size":                 32,
    "seed":                       0,
    "min_count":                  5,                 # occurrences a token type needs to be ranked
    "threads":                    4,                 # CPU threads (at most 8 on this machine)
    "drop_unknown_config_fields": True,
    "cache_dir":                  None,              # None -> ~/.cache/tokenized_cache (the runs' loaders)
}

_THREADS = int(CONFIG["threads"])
for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                  "VECLIB_MAXIMUM_THREADS"):
    os.environ[_variable] = str(_THREADS)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


def main() -> None:
    import warnings
    from pathlib import Path

    import torch

    from vfe3.cpu_linalg import batched_cpu_lu_guard
    from vfe3.paper.runs import find_run_folder
    from vfe3.posthoc.information_transfer import (
        run_checkpoint_comparison, run_checkpoint_context_comparison, run_checkpoint_information)

    torch.set_num_threads(_THREADS)
    warnings.filterwarnings("ignore", category=UserWarning)
    root = Path(__file__).resolve().parent
    if CONFIG["compare"] is not None and CONFIG["compare_by"] == "context":
        first, second = (find_run_folder(run, base=root) for run in CONFIG["compare"])
        with batched_cpu_lu_guard():
            report = run_checkpoint_context_comparison(
                first, second, root / "vfe3_runs" / "information_transfer", targets=CONFIG["compare_positions"],
                contexts=CONFIG["compare_contexts"], pivot=CONFIG["compare_pivot"],
                log=lambda message: print(message, flush=True),
                **{key: CONFIG[key] for key in ("checkpoint", "split", "seed", "cache_dir",
                                                "drop_unknown_config_fields")})
        print(f"\nloss on the same {report['targets']} target tokens: {report['first']} | {report['second']}")
        for k, a, b, gap, sem in zip(report["contexts"], report["loss_first"], report["loss_second"],
                                     report["gap"], report["gap_sem"]):
            print(f"  context {k:>3}: {a:.3f} | {b:.3f}   gap {gap:+.3f} +- {sem:.3f}")
        print(f"  gap added beyond {report['pivot']} tokens: {report['gap_added_beyond_pivot']:+.3f} "
              f"+- {report['gap_added_beyond_pivot_sem']:.3f}; by class of the predicted token:")
        for row in sorted(report["by_class"], key=lambda r: -r["gap_added_beyond_pivot"]):
            print(f"    {row['class']:<17} n={row['count']:>5}  near {row['gap_at_pivot']:+.3f}  full "
                  f"{row['gap_at_longest']:+.3f}  beyond {row['gap_added_beyond_pivot']:+.3f} "
                  f"+- {row['gap_added_beyond_pivot_sem']:.3f}")
        return
    if CONFIG["compare"] is not None:
        shared = ("checkpoint", "split", "context", "horizon", "substitutes", "batch_size", "seed", "cache_dir",
                  "drop_unknown_config_fields")
        first, second = (find_run_folder(run, base=root) for run in CONFIG["compare"])
        with batched_cpu_lu_guard():
            report = run_checkpoint_comparison(
                first, second, root / "vfe3_runs" / "information_transfer", positions=CONFIG["compare_positions"],
                log=lambda message: print(message, flush=True), **{key: CONFIG[key] for key in shared})
        print(f"\nloss gap {report['first']} - {report['second']} per predicted token, by distance from token j")
        for lag, (gap, extra, sem) in enumerate(zip(report["gap_by_lag"], report["extra_from_token_by_lag"],
                                                    report["extra_from_token_by_lag_sem"]), start=1):
            print(f"  lag {lag}: gap {gap:+.3f}, of which the second model draws {extra:+.3f} +- {sem:.3f} "
                  "more from token j")
        return
    keys =("checkpoint", "split", "edge_windows", "edge_distance", "positions", "context", "horizon",
            "substitutes", "batch_size", "seed", "min_count", "cache_dir", "drop_unknown_config_fields")
    for run in CONFIG["runs"]:
        with batched_cpu_lu_guard():
            report = run_checkpoint_information(
                find_run_folder(run, base=root), root / "vfe3_runs" / "information_transfer",
                log=lambda message: print(message, flush=True), **{key: CONFIG[key] for key in keys})
        for part, column in (("edges", "sent_nats"), ("substitution", "nats")):
            if part not in report:
                continue
            print(f"\n{report['run']}: {part}, by token class")
            for row in sorted(report[part]["by_class"], key=lambda r: -r[column]):
                print(f"  {row['class']:<17} n={row['count']:>5}  {row[column]:8.3f} +- {row[column + '_sem']:.3f} nats")
            ranked = report[part]["by_type"]
            print("  most:  " + "  ".join(f"{r['token']!r} {r['mean']:.2f}" for r in ranked[:10]))
            print("  least: " + "  ".join(f"{r['token']!r} {r['mean']:.3f}" for r in ranked[-10:][::-1]))


if __name__ == "__main__":
    main()
