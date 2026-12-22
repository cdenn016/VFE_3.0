r"""Click-to-run: the H8 edge-loop holonomy of trained edge-link checkpoints, no training.

Edit ``CONFIG`` below and run ``python edge_holonomy_analysis.py``; there is no command-line configuration.

For each listed run (``content_link_edges`` ``"lowrank"`` or ``"pure_gauge"``) the script loads a checkpoint and
its cached evaluation stream, runs the trained model on evenly spaced windows, and measures on sampled strict
triangles :math:`k < j < i` of every layer the edge loop

.. math::
    Q_{ijk} = E_{jk}E_{ik}^{-1}E_{ij}\,g_j,\qquad
    E_{jk}\bigl(G_{ik}^{-1}G_{ij}G_{jk}\bigr)E_{jk}^{-1} = Q_{ijk}\,e^{L},

of :mod:`vfe3.posthoc.edge_holonomy`. :math:`Q_{ijk} = I` on the pure-gauge control, where every triangle has
the holonomy class of :math:`e^{L}`; the curved arm is read against that zero and against the size of its own
links (``edge_part_norm``). Triangles are drawn in proportion to the head-mean path weight
:math:`\bar\beta_{ij}\bar\beta_{jk}`. Reports go to ``vfe3_runs/edge_holonomy/<run>_<split>.json``; no run
artifact is modified. A run without edge links is reported as not applicable.
"""

import os

CONFIG = {
    "runs": (),                                      # run directories holding best_model.pt or final_model.pt
    "checkpoint":                 None,              # None -> best_model.pt, else final_model.pt; or a file name
    "split":                      "validation",
    "max_windows":                64,                # None -> the whole split; an int -> evenly spaced subset
    "n_triangles":                256,               # sampled triangles per window and layer
    "seed":                       0,                 # of the triangle sample
    "batch_size":                 8,                 # windows per forward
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

    from vfe3.posthoc.edge_holonomy import run_checkpoint_edge_holonomy
    from vfe3.posthoc.interventions import NotApplicable

    if not CONFIG["runs"]:
        raise ValueError("set CONFIG['runs'] to the trained edge-link run directories")
    torch.set_num_threads(_THREADS)
    out_dir = Path(__file__).resolve().parent / "vfe3_runs" / "edge_holonomy"
    for run in CONFIG["runs"]:
        run_dir = Path(run)
        try:
            report = run_checkpoint_edge_holonomy(
                run_dir, CONFIG["split"], CONFIG["max_seq_len"], CONFIG["eval_stride"], CONFIG["device"],
                checkpoint=CONFIG["checkpoint"], n_triangles=CONFIG["n_triangles"], seed=CONFIG["seed"],
                precision=CONFIG["precision"], batch_size=CONFIG["batch_size"], max_windows=CONFIG["max_windows"],
                allow_stream_mismatch=CONFIG["allow_stream_mismatch"],
                drop_unknown_config_fields=CONFIG["drop_unknown_config_fields"], cache_dir=CONFIG["cache_dir"],
                out_path=out_dir / f"{run_dir.name}_{CONFIG['split']}.json",
                log=lambda message: print(message, flush=True))
        except NotApplicable as exc:
            print(f"\n{run_dir.name}: not applicable ({exc})")
            continue
        cap = report["max_norm"]
        print(f"\n{report['run']}: {report['mode']}, cap {'none' if cap is None else cap}, rank {report['rank']}, "
              f"CE {report['ce']:.4f} on {report['scored_targets']} targets")
        print("  layer  triangles  loop defect q50 / q90 / max              class defect q50  edge part q50")
        for row in report["layers"]:
            loop = row["edge_loop_defect"]
            print(f"  {row['layer']:>5}  {row['n_triangles']:>9}  {loop['q50']:.4e} / {loop['q90']:.4e} / "
                  f"{loop['max']:.4e}  {row['class_defect']['q50']:>16.4e}  {row['edge_part_norm']['q50']:>13.4e}")
        print(report["out_path"])


if __name__ == "__main__":
    main()
