r"""Click-to-run depth-route measurement. GPU execution requires author approval.

Edit this experiment's CONFIG only. Existing training settings are never read
or changed. See docs/route-dependence/design.md for definitions and scope.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

CONFIG = {
    "output_parent": "docs/route-dependence/results",
    "data_parquet": None,  # None: the test split at data_revision, read from the HuggingFace cache only
    "data_revision": "6231e49f19a707241d6b84d9cff60a3a86b85a85",
    "models": ["gpt2", "pythia", "attention_only", "vfe3"],
    "gpt2_repo": "openai-community/gpt2",
    "gpt2_revision": "607a30d783dfa663caf39e06633721c8d4cfcd7e",
    "pythia_repo": "EleutherAI/pythia-160m",
    "pythia_revision": "50f5173d932e8e61f858120bcb800b97af589f46",
    "attention_only_repo": "NeelNanda/redwood-attn-only-2l",
    "attention_only_revision": "cff40bd821a56005cca45e728bacfd7570c41330",
    "vfe_run": "29.83_wikitext-103_K256_block_glk_mlp_s6",  # looked up under vfe3_runs and $VFE3_RUN_ARCHIVE
    "vfe_checkpoint": "best_model.pt",  # validation-selected; final_model.pt is a separate arm
    "seed": 40,
    "random_seed": 6,  # one initialization per architecture: descriptive pilot
    "selection_windows": 2,  # head selection only; excluded from route summaries
    "measurement_windows": 4,
    "window_tokens": 64,
    "endpoint_span": 8,  # k to i; seven strict interior routes, all measured
    "squares_per_endpoint": 8,
    "probes": 8,  # shared Rademacher probes; also report first-half estimates
    "null_tolerance": 2e-5,
    "parity_atol": 2e-4,
    "parity_rtol": 2e-4,
    "chain_tolerance": 2e-3,
    "max_seconds": 1800,  # serial wall-time cap; incomplete runs stay labeled incomplete
    "resume_from": "docs/route-dependence/results/20261024T172849Z",
    "resume_exclude_arms": [["vfe3", "trained"],["vfe3", "random"]],
    "resume_reason": "Keep six completed standard/control arms; recompute VFE JVPs with the once-differentiable score wrapper bypassed by its identical torch body.",
}

import hashlib
import itertools
import json
import math
import random
import subprocess
import sys
import time
import traceback
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from route_dependence import prepare_transformers
from route_dependence.core import compare_maps, content_route, induction_scores, log_rho, probe_routes, route_coherence


def require_gpu_approval() -> None:
    """Reject execution before device discovery unless the author approved it."""
    if os.environ.get("VFE_ROUTE_GPU_APPROVED") != "yes":
        raise RuntimeError("GPU run awaits the author's explicit yes. Set VFE_ROUTE_GPU_APPROVED=yes only after approval.")
    if os.environ.get("VFE3_TEST_DEVICE") != "cuda":
        raise RuntimeError("Set the repository GPU device variable VFE3_TEST_DEVICE=cuda.")
    if not torch.cuda.is_available():
        raise RuntimeError(f"CUDA unavailable to {sys.executable}; use $CUDA_PYTHON.")


def sha256(path: Path) -> str:
    """Hash an input artifact in bounded memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    """Save strict JSON; nonfinite measurements are errors, not silent NaNs."""
    path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")


def resume_inputs(cfg: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]], set[tuple[str,str]]]:
    """Reuse complete saved arms; explicitly excluded or partial arms are recomputed."""
    if not cfg.get("resume_from"):
        return {}, [], set()
    folder = Path(__file__).parent / cfg["resume_from"]
    previous = json.loads((folder/"manifest.json").read_text(encoding="utf-8"))
    for key,value in previous["config"].items():
        if key not in ("resume_from","resume_exclude_arms","resume_reason","max_seconds") and cfg.get(key) != value:
            raise ValueError(f"Resume configuration differs at {key}")
    saved = [json.loads(line) for line in (folder/"rows.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    excluded = {tuple(pair) for pair in cfg.get("resume_exclude_arms",[])}
    complete: set[tuple[str,str]] = set()
    from collections import Counter

    for arm in previous["arms"]:
        key = (arm["model"],arm["arm"])
        if key in excluded:
            continue
        architecture = arm.get("config",{})
        layers = architecture.get("n_layer",architecture.get("num_hidden_layers",architecture.get("n_layers")))
        if layers is None:
            continue
        arm_rows = [r for r in saved if (r["model"],r["arm"]) == key]
        counts = Counter((r["window"],r["layer"],r.get("stratum","uniform"),r["measure"],r.get("variant")) for r in arm_rows)
        valid = len(arm.get("tokens",[])) == cfg["selection_windows"]+cfg["measurement_windows"]
        for window in range(cfg["selection_windows"],cfg["selection_windows"]+cfg["measurement_windows"]):
            for layer in range(layers-1):
                for stratum in ("uniform","induction_candidate"):
                    cell = [r for r in arm_rows if r["window"]==window and r["layer"]==layer and r.get("stratum","uniform")==stratum]
                    if not cell:
                        if stratum == "uniform":
                            valid = False
                        continue
                    distance = cell[0]["i"]-cell[0]["k"]
                    square_count = min(cfg["squares_per_endpoint"],math.comb(distance-1,2))
                    expected = {("content",None):square_count,("content_null",None):square_count}
                    expected.update({("coherence",v):1 for v in ("content_tangent","frozen","routing_no_local","full")})
                    expected.update({("jvp",v):square_count for v in ("content_tangent","frozen","routing_no_local","full","routing_contrast","local_contrast","interaction")})
                    valid &= all(counts[window,layer,stratum,measure,variant] == count for (measure,variant),count in expected.items())
        if valid:
            complete.add(key)
    inherited = [{**row,"measurement_run":row.get("measurement_run",folder.name)} for row in saved
                 if (row["model"],row["arm"]) in complete]
    return previous,inherited,complete


def select_texts(path: Path, count: int, seed: int) -> list[dict[str, Any]]:
    """Sample distinct WikiText test articles from an existing parquet cache."""
    import re
    import pyarrow.parquet as parquet

    if not path.is_file():
        raise FileNotFoundError(f"Held-out WikiText cache missing: {path}. No synthetic or train-split fallback.")
    lines = parquet.read_table(path, columns=["text"])["text"].to_pylist()
    articles: list[str] = []
    current: list[str] = []
    for line in lines:
        if re.match(r"^\s*=\s+[^=].*[^=]\s+=\s*$", line) and current:
            articles.append("\n".join(current)); current = []
        current.append(line)
    if current:
        articles.append("\n".join(current))
    candidates = [i for i, text in enumerate(articles) if len(text) >= 4096]
    if len(candidates) < count:
        raise ValueError(f"Need {count} distinct test articles, found {len(candidates)} with >=4096 characters.")
    rng = random.Random(seed)
    result = []
    for article in rng.sample(candidates, count):
        offset = rng.randrange(len(articles[article]) - 4096 + 1)
        text = articles[article][offset:offset+4096]
        result.append({"article": article, "character_offset": offset, "text": text,
                       "text_sha256": hashlib.sha256(text.encode()).hexdigest()})
    return result


def resolve_data_parquet(cfg: dict[str, Any]) -> Path:
    """The configured parquet, else the pinned WikiText-103 test split in the HuggingFace cache (never downloads)."""
    if cfg["data_parquet"]:
        return Path(cfg["data_parquet"])
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download("Salesforce/wikitext", "wikitext-103-v1/test-00000-of-00001.parquet",
                                repo_type="dataset", revision=cfg["data_revision"], local_files_only=True))


def resolve_vfe_run(cfg: dict[str, Any]) -> Path:
    """The run folder ``cfg["vfe_run"]`` names, under ``vfe3_runs`` or ``$VFE3_RUN_ARCHIVE``."""
    from vfe3.paper.runs import find_run_folder

    return find_run_folder(cfg["vfe_run"], base=Path(__file__).resolve().parent)


def load_arm(name: str, trained: bool, cfg: dict[str, Any]) -> tuple[Any, Any, dict[str, Any]]:
    """Load one model at a time; never train or modify checkpoint artifacts."""
    prepare_transformers()
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    if name in ("gpt2", "pythia"):
        from route_dependence.hf_models import HFAdapter, random_model
        repo, rev = cfg[f"{name}_repo"], cfg[f"{name}_revision"]
        conf = AutoConfig.from_pretrained(repo, revision=rev)
        conf._attn_implementation = "eager"
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(cfg["random_seed"])
            model = AutoModel.from_pretrained(repo, revision=rev, config=conf, dtype=torch.float32) if trained else random_model(conf,cfg["random_seed"])
        dtypes = {str(p.dtype) for p in model.parameters() if p.is_floating_point()}
        if dtypes != {"torch.float32"}:
            raise ValueError(f"Measurement requires fp32 parameters; got {dtypes}")
        adapter = HFAdapter(model.to(device="cuda",dtype=torch.float32))
        tokenizer = AutoTokenizer.from_pretrained(repo, revision=rev)
        notes = {"repo": repo, "revision": rev, "config": conf.to_dict(),"parameter_dtypes":sorted(dtypes)}
    elif name == "attention_only":
        from route_dependence.attention_only import AttentionOnlyAdapter
        repo, rev = cfg["attention_only_repo"], cfg["attention_only_revision"]
        adapter = AttentionOnlyAdapter.from_pretrained(repo, revision=rev, trained=trained,
                                                       seed=cfg["random_seed"], device="cuda")
        tokenizer = AutoTokenizer.from_pretrained(cfg["gpt2_repo"], revision=cfg["gpt2_revision"])
        notes = {"repo": repo, "revision": rev, "config": adapter.config,
                 "native_reference": "independent LN+SDPA reconstruction; actual TransformerLens parity not executed"}
    elif name == "vfe3":
        from route_dependence.vfe_model import VFEAdapter
        adapter = VFEAdapter(resolve_vfe_run(cfg), "cuda", trained, cfg["random_seed"], cfg["vfe_checkpoint"])
        tokenizer = AutoTokenizer.from_pretrained(cfg["gpt2_repo"], revision=cfg["gpt2_revision"])
        notes = {"run": cfg["vfe_run"], "checkpoint": cfg["vfe_checkpoint"], "load_notes": adapter.load_notes,
                 "state": adapter.state_description, "jvp_scoring_kernel": "torch"}
    else:
        raise ValueError(f"Unknown model {name}")
    return adapter, tokenizer, notes


def validate_window(adapter: Any, ids: torch.Tensor, cfg: dict[str, Any]) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Require native replay and value-preserving derivative switches at each layer."""
    with torch.no_grad():
        hidden = adapter.native_hidden(ids)
        betas = []
        for layer in range(len(adapter.layers)):
            for frozen, bypass in itertools.product((False, True), repeat=2):
                y, beta = adapter.evaluate(layer, hidden[layer], frozen, bypass)
                torch.testing.assert_close(y, hidden[layer+1], atol=cfg["parity_atol"], rtol=cfg["parity_rtol"])
            betas.append(beta.detach())
    return hidden, betas


def select_heads(scores: list[list[dict[str, Any]]], layers: int) -> list[dict[str, Any]]:
    """Choose one adjacent previous-token/prefix-matching candidate pair per depth."""
    pairs = []
    for layer in range(layers-1):
        low = torch.tensor([window[layer]["previous_token"] for window in scores]).mean(0)
        total = sum(window[layer+1]["eligible_queries"] for window in scores)
        high = None
        if total:
            high = sum(torch.tensor(window[layer+1]["prefix_match"]) * window[layer+1]["eligible_queries"]
                       for window in scores if window[layer+1]["eligible_queries"]) / total
        pairs.append({"lower_head": int(low.argmax()), "upper_head": None if high is None else int(high.argmax()),
                      "previous_token_scores": low.tolist(), "prefix_match_scores": None if high is None else high.tolist(),
                      "eligible_queries": total, "status": "candidate_only" if total else "no_eligible_calibration_queries"})
    return pairs


def measure_endpoint(adapter: Any, hidden: list[torch.Tensor], betas: list[torch.Tensor],
                     layer: int, k: int, i: int, cfg: dict[str, Any], seed: int,
                     pair: dict[str, Any], force_previous_route: bool = False) -> list[dict[str, Any]]:
    """Measure strict squares, JVP factorial contrasts, coherence, and skip paths."""
    rng = random.Random(seed)
    squares = list(itertools.combinations(range(k+1, i), 2))
    squares = rng.sample(squares, min(cfg["squares_per_endpoint"], len(squares)))
    if force_previous_route and not any(j == k+1 for j, _ in squares):
        squares[0] = (k+1, k+2)
    m0, m1 = adapter.head_maps(layer).detach(), adapter.head_maps(layer+1).detach()
    b0, b1 = betas[layer], betas[layer+1]
    rows = []
    for j, jp in squares:
        for shared in (False, True):
            p, lp = content_route(m0, m1, b0, b1, k, j, i, shared)
            q, lq = content_route(m0, m1, b0, b1, k, jp, i, shared)
            stats = compare_maps(p, q, lp, lq)
            if shared and stats["delta"] is not None and stats["delta"] > cfg["null_tolerance"]:
                raise AssertionError(f"Head-mean null failed: {stats}")
            row = {"measure": "content_null" if shared else "content", "k": k, "j": j, "jp": jp, "i": i, **stats}
            if not shared:
                row["log_rho_gh"] = log_rho(b0, b1, k, j, jp, i)
                h, g = pair["lower_head"], pair["upper_head"]
                row["candidate_route_mass"] = None if g is None else float(b0[h, j, k]*b1[g, i, j])
                row["candidate_log_rho"] = None if g is None else row["log_rho_gh"][g][h]
            rows.append(row)
    width = getattr(adapter, "probe_width", hidden[layer].shape[-1])
    out_width = getattr(adapter, "output_width", width)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    probes = (torch.randint(0, 2, (cfg["probes"], width), generator=gen)*2-1).to(device=hidden[layer].device, dtype=hidden[layer].dtype)
    residual = bool(adapter.model.cfg.attention_residual) if hasattr(adapter, "probe_width") else True
    variants: dict[str, torch.Tensor] = {}
    for name, freeze, bypass in (("content_tangent", True, True), ("frozen", True, False),
                                  ("routing_no_local", False, True), ("full", False, False)):
        f0 = lambda x: adapter.evaluate(layer, x, freeze, bypass)[0]
        f1 = lambda x: adapter.evaluate(layer+1, x, freeze, bypass)[0]
        sketches = probe_routes(f0, f1, hidden[layer], hidden[layer+1], k, i, probes,
                                residual=residual, output_width=out_width)
        variants[name] = sketches["interior"]
        if name == "content_tangent":
            for j in range(k+1, i):
                p, lp = content_route(m0, m1, b0, b1, k, j, i)
                expected = (probes.double() @ p.double().T) * math.exp(lp)
                actual = sketches["interior"][j-k-1].double()
                relative = (actual-expected).norm().item() / max(expected.norm().item(), 1e-30)
                if relative > cfg["chain_tolerance"]:
                    raise AssertionError(f"Frozen content JVP differs from linear attention map: {relative}")
        error = (sketches["all"].double().sum(0)-sketches["total"].double()).norm().item() / max(sketches["total"].double().norm().item(), 1e-30)
        if not math.isfinite(error) or error > cfg["chain_tolerance"]:
            raise AssertionError(f"Full-state intermediate route sum failed: {error}")
        rows.append({"measure": "coherence", "variant": name, "k": k, "i": i,
                     "interior": route_coherence(sketches["interior"]), "all_state_routes": route_coherence(sketches["all"]),
                     "chain_relative_error": error, "skip_first_probe_norm": float(sketches["skip_first"].double().norm()),
                     "skip_second_probe_norm": float(sketches["skip_second"].double().norm()),
                     "endpoint_note": "endpoint non-skip terms may include local-only processing"})
    variants["routing_contrast"] = variants["routing_no_local"]-variants["content_tangent"]
    variants["local_contrast"] = variants["frozen"]-variants["content_tangent"]
    variants["interaction"] = variants["full"]-variants["routing_no_local"]-variants["frozen"]+variants["content_tangent"]
    for name, routes in variants.items():
        for j, jp in squares:
            p, q = routes[j-k-1], routes[jp-k-1]
            rows.append({"measure": "jvp", "variant": name, "k": k, "j": j, "jp": jp, "i": i,
                         **compare_maps(p, q), "half_probe_delta": compare_maps(p[:len(probes)//2], q[:len(probes)//2])["delta"]})
    return rows


def summarize(rows: list[dict[str, Any]], status: str) -> dict[str, Any]:
    """Summarize within each arm/depth; route rows are nested, not independent replicates."""
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row["model"], row["arm"], row["layer"], row["measure"], row.get("variant"), row.get("stratum","uniform")].append(row)
    result = []
    for key, values in groups.items():
        field = "interior" if key[3] == "coherence" else "delta"
        valid = [row[field] for row in values if row.get(field) is not None]
        med = None if not valid else float(torch.tensor(valid).median())
        by_window: dict[int, list[float]] = defaultdict(list)
        for row in values:
            if row.get(field) is not None:
                by_window[row["window"]].append(row[field])
        result.append({"model": key[0], "arm": key[1], "layer": key[2], "measure": key[3], "variant": key[4],
                       "stratum": key[5],
                       "statistic": field, "median": med, "rows": len(values), "undefined": len(values)-len(valid),
                       "window_means": {str(w): sum(v)/len(v) for w,v in by_window.items()}})
    # Paired contrasts use windows as units. No population inference from one trained seed.
    paired = []
    indexed = {(r["model"],r["arm"],r["layer"],r["measure"],r["variant"],r["stratum"]):r for r in result}
    for row in result:
        if row["arm"] != "trained":
            continue
        other = indexed.get((row["model"],"random",row["layer"],row["measure"],row["variant"],row["stratum"]))
        if other:
            common = row["window_means"].keys() & other["window_means"].keys()
            paired.append({"model":row["model"],"layer":row["layer"],"measure":row["measure"],"variant":row["variant"],
                           "stratum":row["stratum"],
                           "trained_minus_random_by_window": {w:row["window_means"][w]-other["window_means"][w] for w in sorted(common)}})
    return {"status": status, "groups": result, "paired": paired,
            "scope": "descriptive pilot: four held-out articles, one trained checkpoint and one new random seed per architecture"}


def write_report(output: Path, manifest: dict[str, Any], summary: dict[str, Any]) -> None:
    """Write the actual command, descriptive results, and one scoped film verdict."""
    lines = ["# Depth-route measurement results", "", f"Status: {manifest['status']}.", "",
             "Exact command and required environment:", "", "```powershell"]
    lines.extend(f"$env:{key}='{value}'" for key,value in manifest["required_environment"].items())
    lines.extend([manifest["command"], "```", "", "Per-depth medians; raw rows and window means remain in JSON.", "",
                  "| Model | Arm | Layer | Stratum | Measure | Variant | Median | Missing |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- |"])
    for group in summary["groups"]:
        value = "undefined" if group["median"] is None else f"{group['median']:.6g}"
        lines.append(f"| {group['model']} | {group['arm']} | {group['layer']} | {group['stratum']} | {group['measure']} | {group['variant'] or ''} | {value} | {group['undefined']} |")
    standard = [g for g in summary["groups"] if g["model"] in ("gpt2","pythia") and g["arm"]=="trained"
                and g["measure"]=="jvp" and g["variant"]=="full" and g["median"] is not None]
    if manifest["status"] != "complete":
        verdict = "The measurement is incomplete, so the film cannot cite it as a completed comparison. The content-map unit test establishes equality of unweighted shared-map route products along attention edges; the trained routed-map and full-Jacobian claims remain bounded by the partial rows and any recorded error. The residual skip is a separate path."
    elif standard:
        low, high = min(g["median"] for g in standard), max(g["median"] for g in standard)
        observed = "show route dependence" if high > 1e-3 else "do not resolve route dependence above a median delta of 0.001"
        verdict = (f"The sampled trained standard transformers {observed}: per-depth full-Jacobian probe medians span {low:.4g} to {high:.4g}. "
                   "This describes the selected short WikiText routes and finite probes, with four article replicates and one checkpoint per architecture. "
                   "The film can state that shared unweighted linear content maps give equal products along attention edges by construction, and separately report the routed-map/Jacobian measurements. "
                   "It cannot infer a distinctive VFE3 flatness property, population training effect, causal induction circuit, or continuum geometric curvature from this experiment; residual skips and local/routing derivatives require their separate qualifications.")
    else:
        verdict = "No usable trained standard-transformer Jacobian summary was recorded, so this run supplies no verdict on their route dependence. Only the content-map unit-test identity can be stated from this package."
    lines.extend(["", "Film verdict:", "", verdict, ""])
    (output/"results.md").write_text("\n".join(lines),encoding="utf-8")


def main() -> int:
    """Run approved, serial, fp32 measurements and preserve partial outputs on failure."""
    require_gpu_approval()
    cfg = CONFIG.copy()
    if cfg["probes"] < 2 or cfg["endpoint_span"] < 3 or cfg["endpoint_span"] >= cfg["window_tokens"]:
        raise ValueError("Need >=2 probes and 3<=endpoint_span<window_tokens.")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    output = Path(__file__).resolve().parent / cfg["output_parent"] / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output.mkdir(parents=True, exist_ok=False)
    sources = [Path(__file__), *Path(__file__).parent.joinpath("route_dependence").glob("*.py")]
    manifest: dict[str, Any] = {"status": "running", "config": cfg, "python": sys.executable,
        "command": f'& "{sys.executable}" "{Path(__file__).resolve()}"',
        "required_environment": {"VFE_ROUTE_GPU_APPROVED":"yes","VFE3_TEST_DEVICE":"cuda","OMP_NUM_THREADS":"4","MKL_NUM_THREADS":"4","OPENBLAS_NUM_THREADS":"4"},
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
        "git_head": subprocess.check_output(["git","rev-parse","HEAD"],cwd=Path(__file__).parent,text=True).strip(),
        "source_sha256": {str(p.relative_to(Path(__file__).parent)):sha256(p) for p in sources}, "arms": []}
    write_json(output/"manifest.json", manifest)
    start = time.monotonic(); rows: list[dict[str, Any]] = []
    spent_before = 0.

    def deadline() -> None:
        if time.monotonic()-start+spent_before > cfg["max_seconds"]:
            raise TimeoutError("Approved serial wall-time budget reached; results incomplete.")

    try:
        previous,inherited,completed_arms = resume_inputs(cfg)
        spent_before = previous.get("logical_elapsed_seconds",previous.get("elapsed_seconds",0.))
        rows.extend(inherited)
        inherited_metadata = {(a["model"],a["arm"]):a for a in previous.get("arms",[]) if (a["model"],a["arm"]) in completed_arms}
        manifest["arms"].extend({**a,"inherited_from":cfg["resume_from"]} for a in inherited_metadata.values())
        if previous:
            manifest["resume"] = {"from":cfg["resume_from"],"completed_arms":[list(a) for a in sorted(completed_arms)],
                "excluded_arms":cfg["resume_exclude_arms"],"inherited_rows":len(inherited),
                "previous_source_sha256":previous["source_sha256"],"previous_error":previous.get("error"),
                "reason":cfg.get("resume_reason","Reuse complete saved arms and recompute excluded arms.")}
        data = resolve_data_parquet(cfg)
        texts = select_texts(data, cfg["selection_windows"]+cfg["measurement_windows"], cfg["seed"])
        manifest["data_sha256"] = sha256(data)
        if previous and previous.get("data_sha256") != manifest["data_sha256"]:
            raise ValueError("Resume data differs from the saved measurement")
        manifest["windows"] = [{k:v for k,v in text.items() if k != "text"} for text in texts]
        if "vfe3" in cfg["models"]:
            run_dir = resolve_vfe_run(cfg)
            manifest["vfe_checkpoint_sha256"] = sha256(run_dir/cfg["vfe_checkpoint"])
            manifest["vfe_config_sha256"] = sha256(run_dir/"config.json")
        # Trained first fixes candidate heads. Random reuses the same indices,
        # endpoints, token windows and probe draws, rather than reselecting heads.
        with (output/"rows.jsonl").open("w",encoding="utf-8") as stream:
            for row in inherited:
                stream.write(json.dumps(row,allow_nan=False)+"\n")
            stream.flush()
            for name in cfg["models"]:
                candidates = None
                for trained in (True, False):
                    deadline()
                    arm = "trained" if trained else "random"
                    if (name,arm) in completed_arms:
                        print(f"{name} {arm}: reusing complete saved arm",flush=True)
                        candidates = inherited_metadata[name,arm].get("candidate_heads",candidates)
                        continue
                    print(f"{name} {arm}: loading", flush=True)
                    adapter, tokenizer, notes = load_arm(name, trained, cfg)
                    arm_meta = {"model": name, "arm": arm, **notes, "tokens": []}
                    manifest["arms"].append(arm_meta)
                    calibration = []
                    for window, text in enumerate(texts):
                        deadline()
                        tokens = tokenizer.encode(text["text"], add_special_tokens=False)[:cfg["window_tokens"]]
                        if len(tokens) != cfg["window_tokens"]:
                            raise ValueError("Held-out text too short; do not substitute a different window per model.")
                        arm_meta["tokens"].append(tokens)
                        ids = torch.tensor(tokens, dtype=torch.long, device="cuda")
                        hidden, betas = validate_window(adapter, ids, cfg)
                        if window < cfg["selection_windows"]:
                            if trained:
                                calibration.append([induction_scores(beta,ids) for beta in betas])
                            if window == cfg["selection_windows"]-1 and trained:
                                candidates = select_heads(calibration,len(adapter.layers))
                                arm_meta["candidate_heads"] = candidates
                            continue
                        assert candidates is not None
                        for layer in range(len(adapter.layers)-1):
                            deadline()
                            seed = cfg["seed"]+10000*window+100*layer
                            k = random.Random(seed).randrange(cfg["window_tokens"]-cfg["endpoint_span"])
                            i = k+cfg["endpoint_span"]
                            endpoints = [("uniform",k,i,seed)]
                            repeated = [(a,b) for a in range(len(ids)) for b in range(a+4,min(len(ids),a+cfg["endpoint_span"]+1))
                                        if tokens[a] == tokens[b]]
                            if repeated and candidates[layer]["upper_head"] is not None:
                                a,b = random.Random(seed+1).choice(repeated)
                                endpoints.append(("induction_candidate",a,b,seed+1))
                            else:
                                arm_meta.setdefault("missing_induction_endpoints",[]).append({"window":window,"layer":layer,
                                    "reason":"no token repetition in span" if not repeated else "no calibrated head pair"})
                            for stratum,a,b,probe_seed in endpoints:
                                deadline()
                                measured = measure_endpoint(adapter,hidden,betas,layer,a,b,cfg,probe_seed,candidates[layer],
                                                            force_previous_route=stratum=="induction_candidate")
                                for row in measured:
                                    row.update(model=name,arm=arm,window=window,layer=layer,stratum=stratum,
                                               probe_seed=probe_seed,candidate_heads=candidates[layer],measurement_run=output.name)
                                    rows.append(row); stream.write(json.dumps(row,allow_nan=False)+"\n")
                            stream.flush()
                            print(f"{name} {arm} window={window} layer={layer}: recorded",flush=True)
                    arm_meta["candidate_heads"] = candidates
                    del hidden, betas, adapter, tokenizer
                    torch.cuda.empty_cache()
                    write_json(output/"manifest.json",manifest)
        manifest["status"] = "complete"
        return_code = 0
    except Exception as error:
        manifest["status"] = "incomplete"
        manifest["error"] = f"{type(error).__name__}: {error}"
        (output/"error.txt").write_text(traceback.format_exc(),encoding="utf-8")
        return_code = 1
    manifest["elapsed_seconds"] = time.monotonic()-start
    manifest["logical_elapsed_seconds"] = manifest["elapsed_seconds"]+spent_before
    write_json(output/"manifest.json",manifest)
    summary = summarize(rows,manifest["status"])
    write_json(output/"summary.json",summary)
    write_report(output,manifest,summary)
    print(f"{manifest['status']}: {output}",flush=True)
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
