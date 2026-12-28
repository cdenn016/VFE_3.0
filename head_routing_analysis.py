r"""Click-to-run: the H6 and H7 routing interventions on trained checkpoints, no training.

Edit ``CONFIG`` below and run ``python head_routing_analysis.py``; there is no command-line configuration.

For each listed run the script loads a checkpoint and its cached evaluation stream and scores, on the same
windows, the trained model and every edit of :mod:`vfe3.posthoc.head_routing`:

* H6 (concentration): every routing row keeps its ``k`` largest weights and is renormalized, in all layers at
  once, for each ``k`` in ``k_values``. The report gives the change of cross-entropy and the mean weight the
  rows retained.
* H7 (head specificity): one head of one layer sends nothing (``ablations``), and two heads of one layer
  exchange their weights (``swaps``), for every head and every pair.

Each change of cross-entropy carries a standard error over batches of windows. With ``max_windows`` the
windows are an evenly spaced subset of the split; ``None`` scores the whole split, which on this CPU is
expensive (1 + len(k_values) + L*H + L*H*(H-1)/2 passes per run, 67 at L=6, H=4). Reports go to
``vfe3_runs/head_routing/<run>_<split>.json``; no run artifact is modified.
"""

import os

CONFIG = {
    "runs": (                                        # run directories holding best_model.pt or final_model.pt
        "paper_arms/k128_paper_arms/base_protocol/evaluated/35.36_evaluated_s23_d23",
        "paper_arms/k128_paper_arms/base_protocol/evaluated/35.05_evaluated_s54_d54",
    ),
    "checkpoint":                 None,              # None -> best_model.pt, else final_model.pt
    "split":                      "validation",
    "k_values":                   (1, 2, 4, 8, 16, 32),
    "ablations":                  True,              # H7: every head of every layer silenced in turn
    "swaps":                      True,              # H7: every pair of heads in every layer exchanged
    "max_windows":                64,                # None -> the whole split; an int -> evenly spaced subset
    "batch_size":                 8,                 # windows per batch; also the unit of the standard error
    "max_seq_len":                None,              # None -> each run's own protocol
    "eval_stride":                None,
    "device":                     "cpu",
    "precision":                  "run",             # "run": the run's amp dtype on CUDA (fp32 on CPU); "fp32"
    "threads":                    8,                 # CPU threads (at most 8 on this machine)
    "allow_stream_mismatch":      False,
    "drop_unknown_config_fields": True,
    "cache_dir":                  None,              # None -> ~/.cache/tokenized_cache (the runs' loaders)
}

_THREADS = int(CONFIG["threads"])
for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                  "VECLIB_MAXIMUM_THREADS"):
    os.environ[_variable] = str(_THREADS)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


def main() -> None:
    from pathlib import Path

    import torch

    from vfe3.paper.runs import find_run_folder
    from vfe3.posthoc.head_routing import run_checkpoint_h6_h7

    torch.set_num_threads(_THREADS)
    out_dir = Path(__file__).resolve().parent / "vfe3_runs" / "head_routing"
    for run in CONFIG["runs"]:
        run_dir = find_run_folder(run, base=Path(__file__).resolve().parent)
        report = run_checkpoint_h6_h7(
            run_dir, CONFIG["split"], CONFIG["max_seq_len"], CONFIG["eval_stride"], CONFIG["device"],
            checkpoint=CONFIG["checkpoint"], k_values=CONFIG["k_values"], ablations=CONFIG["ablations"],
            swaps=CONFIG["swaps"], precision=CONFIG["precision"], batch_size=CONFIG["batch_size"],
            max_windows=CONFIG["max_windows"], allow_stream_mismatch=CONFIG["allow_stream_mismatch"],
            drop_unknown_config_fields=CONFIG["drop_unknown_config_fields"], cache_dir=CONFIG["cache_dir"],
            out_path=out_dir / f"{run_dir.name}_{CONFIG['split']}.json",
            log=lambda message: print(message, flush=True))
        print(f"\n{report['run']}: full CE {report['full']['ce']:.4f} on {report['full']['scored_targets']} targets")
        for k, row in report["top_k"].items():
            print(f"  top_k={k:>3}  dCE {row['delta_ce']:+.4f}  retained mass {row['retained_mass_mean']:.3f}")
        for layer, row in report["by_layer"].items():
            ablate = "  ".join(f"h{h} {d:+.4f}" for h, d in row["ablate"].items())
            print(f"  layer {layer}: ablate {ablate}")
        print(report["out_path"])


if __name__ == "__main__":
    main()
