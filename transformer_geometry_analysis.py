r"""Click-to-run: float64 geometry of attention value/output maps, no training.

Edit ``CONFIG`` below and run ``python transformer_geometry_analysis.py``; there is no command-line configuration.

For each listed model the script extracts the per-head query, key, value and output maps and reports, per layer
and in summary, the real-logarithm obstruction of :math:`cI + \sum_h W_O^h W_V^h` and of each head's
:math:`cI + W_V^h W_O^h` (Culver's criterion), the oblique projectors :math:`\Pi_h = T^{-1}\Delta_h T` of the
stacked value maps, and the Q/K and V/O Gram balance (:mod:`vfe3.posthoc.transformer_geometry`). Standard
transformers use :math:`c = 1`. VFE runs (``kind="vfe"``) use :math:`c = 0` with the chart's effective receiving
map, so the matrix is the content link :math:`O'T` itself (:math:`e^{OT}` in the exponential chart, which has a
real logarithm by construction).

``kind`` is one of ``"baseline_checkpoint"`` (a ``vfe3.baseline`` bundle), ``"hf_gpt2"`` and ``"hf_gpt_neox"``
(a Hugging Face model id, read from the local cache only), ``"transformer_lens"`` (a ``.pth`` file or a cached
Hugging Face repository holding one), and ``"vfe"`` (a checkpoint, a map snapshot, or a ``map_snapshots``
directory, whose last step is read; a snapshot carries no config, so its entry must give ``content_link_chart``).
A checkpoint source that is not a local path is read as ``<run folder>/<file>`` and its run folder is looked up
in the run archive (:func:`vfe3.paper.runs.find_run_folder`). ``name`` None takes the checkpoint's run directory
name. Reports go to ``vfe3_runs/transformer_geometry/<name>.json``; no run artifact is modified.
"""

import os

_TF_MATCHED = "paper_arms/k128_paper_arms/base_protocol/tf_matched_total"

CONFIG = {
    "models": (
        {"name": None, "kind": "baseline_checkpoint",
         "source": _TF_MATCHED + "/29.98_tf_matched_total_s6_d3/best_model.pt"},
        {"name": None, "kind": "baseline_checkpoint",
         "source": _TF_MATCHED + "/29.99_tf_matched_total_s23_d23/best_model.pt"},
        {"name": None, "kind": "baseline_checkpoint",
         "source": _TF_MATCHED + "/29.92_tf_matched_total_s54_d54/best_model.pt"},
        {"name": "gpt2", "kind": "hf_gpt2", "source": "gpt2"},
        {"name": "pythia-160m", "kind": "hf_gpt_neox", "source": "EleutherAI/pythia-160m"},
        {"name": "redwood-attn-only-2l", "kind": "transformer_lens", "source": "NeelNanda/redwood-attn-only-2l"},
        {"name": "25.12", "kind": "vfe",
         "source": "25.12_wikitext-103_K192_block_glk_mlp_s6/best_model.pt",
         "content_link_chart": None},              # None -> the checkpoint's config; required for a snapshot
    ),
    "threads": 8,                                  # CPU threads (at most 8 on this machine)
    "out_dir": None,                               # None -> vfe3_runs/transformer_geometry
}

_THREADS = int(CONFIG["threads"])
for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                  "VECLIB_MAXIMUM_THREADS"):
    os.environ[_variable] = str(_THREADS)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("USE_TF", "0")                 # transformers would otherwise probe TensorFlow


def main() -> None:
    import json
    from pathlib import Path

    import torch

    from vfe3.paper.runs import find_run_folder
    from vfe3.posthoc.transformer_geometry import analyze_source, format_summary

    torch.set_num_threads(_THREADS)
    out_dir = Path(CONFIG["out_dir"]) if CONFIG["out_dir"] else Path(__file__).resolve().parent / "vfe3_runs" / "transformer_geometry"
    out_dir.mkdir(parents=True, exist_ok=True)
    for entry in CONFIG["models"]:
        source = entry["source"]
        if entry["kind"] in ("baseline_checkpoint", "vfe"):
            root = Path(__file__).resolve().parent
            path = root / source
            if not path.exists():
                path = find_run_folder(Path(source).parent, base=root) / path.name
            source = str(path)
        name = entry["name"] or Path(source).parent.name
        report = analyze_source(entry["kind"], source, content_link_chart=entry.get("content_link_chart"))
        report["name"] = name
        out_path = out_dir / f"{name}.json"
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(format_summary(name, report["summary"]), flush=True)
        print(f"  {out_path}", flush=True)


if __name__ == "__main__":
    main()
