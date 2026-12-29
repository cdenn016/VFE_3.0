"""Tiny end-to-end endpoint measurement and approval-gate contracts."""

from pathlib import Path

import pytest
import torch

from measure_depth_routes import CONFIG, measure_endpoint, require_gpu_approval, resolve_data_parquet, summarize
from route_dependence.attention_only import AttentionOnlyAdapter, random_state


def test_unapproved_entry_stops_before_device_discovery(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VFE_ROUTE_GPU_APPROVED", raising=False)

    def forbidden() -> bool:
        raise AssertionError("Unapproved GPU discovery")

    monkeypatch.setattr(torch.cuda, "is_available", forbidden)
    with pytest.raises(RuntimeError, match="author"):
        require_gpu_approval()


def test_tiny_endpoint_records_all_measures_and_zero_null() -> None:
    cfg = {"n_layers":2,"d_model":8,"n_heads":2,"d_head":4,"n_ctx":5,"d_vocab":7,
           "eps":1e-5,"attn_only":True,"normalization_type":"LN",
           "positional_embedding_type":"shortformer","attention_dir":"causal","init_mode":"gpt2"}
    adapter = AttentionOnlyAdapter(cfg,{k:v.double() for k,v in random_state(cfg,7).items()})
    hidden = adapter.native_hidden(torch.tensor([0,2,4,2,6]))
    betas = [adapter.evaluate(l,hidden[l])[1] for l in range(2)]
    config = {**CONFIG,"probes":4,"squares_per_endpoint":2}
    pair = {"lower_head":0,"upper_head":1}
    rows = measure_endpoint(adapter,hidden,betas,0,0,4,config,7,pair,force_previous_route=True)
    assert any(r.get("j") == 1 for r in rows if r["measure"] == "content")
    assert {r["measure"] for r in rows} == {"content","content_null","jvp","coherence"}
    assert all(r["delta"] < 1e-10 for r in rows if r["measure"] == "content_null")
    assert {r.get("variant") for r in rows if r["measure"] == "jvp"} == {
        "full","frozen","content_tangent","routing_no_local","routing_contrast","local_contrast","interaction"}
    for row in rows:
        row.update(model="tiny",arm="trained",window=0,layer=0)
    result = summarize(rows,"complete")
    assert result["status"] == "complete" and result["groups"]


def test_unset_data_parquet_resolves_from_the_cache_only(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("huggingface_hub")
    seen: dict[str, object] = {}

    def fake(repo: str, filename: str, **kwargs: object) -> str:
        seen.update(kwargs)
        return "cached.parquet"

    monkeypatch.setattr("huggingface_hub.hf_hub_download", fake)
    assert resolve_data_parquet({**CONFIG, "data_parquet": None}) == Path("cached.parquet")
    assert seen["local_files_only"] is True and seen["revision"] == CONFIG["data_revision"]
