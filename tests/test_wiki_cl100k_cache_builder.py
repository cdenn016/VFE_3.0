r"""Offline CPU unit tests for ``build_wiki_cl100k_cache.py``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import pytest
import torch

import build_wiki_cl100k_cache as builder
import vfe3.data.datasets as D

Batch = Tuple[List[Optional[str]], List[Optional[str]]]


def _make_mock_shards(
    dataset: str,
    shard_batches: Dict[str, List[Batch]],
    monkeypatch: pytest.MonkeyPatch,
    *,
    opened: Optional[List[str]] = None,
) -> Tuple[str, ...]:
    names = tuple(shard_batches.keys())
    monkeypatch.setattr(builder, "shard_files", lambda ds: names if ds == dataset else ())

    def fake_iter(file_name: str, *, batch_rows: int = builder.BATCH_ROWS) -> Iterator[Batch]:
        if opened is not None:
            opened.append(file_name)
        all_ids: List[Optional[str]] = []
        all_texts: List[Optional[str]] = []
        for ids, texts in shard_batches[file_name]:
            all_ids.extend(ids)
            all_texts.extend(texts)
        for start in range(0, len(all_ids), batch_rows):
            yield all_ids[start:start + batch_rows], all_texts[start:start + batch_rows]

    monkeypatch.setattr(builder, "_iter_shard_batches", fake_iter)
    return names


def _expected_articles_by_split(
    dataset: str,
    shard_batches: Dict[str, List[Batch]],
    *,
    split_seed: int,
    val_permille: int,
    test_permille: int,
) -> Dict[str, List[Tuple[str, str]]]:
    routed: Dict[str, List[Tuple[str, str]]] = {split: [] for split in builder.SPLITS}
    seen: set[str] = set()
    row_idx = 0
    for batches in shard_batches.values():
        for ids, texts in batches:
            for raw_id, raw_text in zip(ids, texts):
                idx = row_idx
                row_idx += 1
                norm = builder._normalize_article(raw_text)
                if norm is None:
                    continue
                key = f"row:{idx}" if raw_id is None or str(raw_id) == "" else str(raw_id)
                if key in seen:
                    continue
                seen.add(key)
                split = builder._assign_split(
                    dataset,
                    key,
                    split_seed=split_seed,
                    val_permille=val_permille,
                    test_permille=test_permille,
                )
                routed[split].append((key, norm))
    return routed


def _sample_articles(dataset: str) -> List[Tuple[Optional[str], Optional[str]]]:
    if dataset == "wiki-ja":
        bodies = [
            "  アンパサンド（&, ）は、並立助詞「…と…」を意味する記号である。\n\n語源の説明。  ",
            "言語（げんご）は、狭義には「声による記号の体系」をいう。12345年！",
            "「日本語の引用」テスト。Trebuchet MS と 'et' の合字。",
            "北海道小樽市花園にかつて存在した喫茶店。1948年に開業した。",
        ]
    elif dataset == "wiki-ar":
        bodies = [
            "  الماء مادةٌ شفافةٌ عديمة اللون والرائحة.\n\nفقرة ثانية.  ",
            "الرِّيَاضِيَّات هي مجموعة من المعارف المجردة (1234).",
            "إستونيا دولة تقع في منطقة بحر البلطيق بشمال أوروبا!",
            "«اختبار» علامات الترقيم العربية والإنكليزية: abc-123.",
        ]
    else:
        bodies = [
            "  Anarchism is a political philosophy.\n\nSecond paragraph with 'contractions'.  ",
            '"Quoted start" and trailing punct!? 12345 numbers.',
            "(Parenthesized) [bracketed] — dash and 3.14159.",
            "No trailing punctuation word at the end",
        ]

    rows: List[Tuple[Optional[str], Optional[str]]] = []
    # Include empty, whitespace-only, None text, missing/empty id, and duplicate id rows.
    rows.append(("empty-1", ""))
    rows.append(("ws-1", "   \n\t  "))
    rows.append(("none-1", None))
    for i in range(60):
        article_id: Optional[str] = None if i == 5 else ("" if i == 11 else f"art-{i}")
        body = bodies[i % len(bodies)]
        rows.append((article_id, f"{body} Article {i}."))
        if i in (0, 7, 15):
            # Duplicate id with different text must be ignored so no article repeats or leaks.
            rows.append((article_id, f"DUPLICATE TEXT FOR {article_id}"))
    return rows


@pytest.mark.parametrize("dataset", ["wiki-en", "wiki-ja", "wiki-ar"])
def test_exact_tokenization_disjointness_and_tpc(
    dataset: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tiktoken = pytest.importorskip("tiktoken")
    enc = tiktoken.get_encoding("cl100k_base")

    rows = _sample_articles(dataset)
    shard_batches: Dict[str, List[Batch]] = {
        "shard-0.parquet": [([r[0] for r in rows[:35]], [r[1] for r in rows[:35]])],
        "shard-1.parquet": [([r[0] for r in rows[35:]], [r[1] for r in rows[35:]])],
    }
    _make_mock_shards(dataset, shard_batches, monkeypatch)

    split_seed = 7
    val_permille = 250
    test_permille = 250
    routed = _expected_articles_by_split(
        dataset,
        shard_batches,
        split_seed=split_seed,
        val_permille=val_permille,
        test_permille=test_permille,
    )
    # Require every split to have at least 2 articles so joining with "\n\n" is exercised.
    for split in builder.SPLITS:
        assert len(routed[split]) >= 2, f"{dataset}/{split} got {len(routed[split])} articles"

    # Article keys must be pairwise disjoint across all splits.
    key_sets = {split: {k for k, _ in items} for split, items in routed.items()}
    assert key_sets["train"].isdisjoint(key_sets["validation"])
    assert key_sets["train"].isdisjoint(key_sets["test"])
    assert key_sets["validation"].isdisjoint(key_sets["test"])

    # Compute exact expected token counts for the first 2 articles of each split.
    targets = {
        split: len(enc.encode_ordinary(builder.ARTICLE_JOINT.join(t for _, t in routed[split][:2])))
        for split in builder.SPLITS
    }

    summary = builder.build(
        dataset=dataset,
        cache_dir=tmp_path,
        token_dtype="int32",
        target_tokens=targets,
        split_seed=split_seed,
        val_permille=val_permille,
        test_permille=test_permille,
        batch_rows=8,
        num_threads=2,
    )
    assert summary["mode"] == "build"
    assert summary["dataset"] == dataset

    for split in builder.SPLITS:
        expected_texts = [t for _, t in routed[split][:2]]
        expected_joined = builder.ARTICLE_JOINT.join(expected_texts)
        expected_ids = enc.encode_ordinary(expected_joined)
        assert all(0 <= tid < 100256 for tid in expected_ids)

        pt = D.cache_path(dataset, split, suffix="pt", cache_dir=tmp_path)
        tokens = D.load_cached_tokens(dataset, split, cache_dir=tmp_path)
        assert tokens.dtype == torch.int32
        assert tokens.tolist() == expected_ids
        assert D.cached_token_count(dataset, split, cache_dir=tmp_path) == len(expected_ids)

        meta = json.loads(Path(str(pt) + ".meta.json").read_text(encoding="utf-8"))
        assert meta["n_articles"] == 2
        assert meta["n_tokens"] == len(expected_ids)
        assert meta["n_chars_source"] == len(expected_joined)
        assert meta["tokenizer_encoding"] == "cl100k_base"
        assert meta["dataset_revision"] == builder.DATASET_REVISION
        assert meta["token_dtype"] == "int32"

        identity = D.cache_source_identity(dataset, split, cache_dir=tmp_path)
        assert identity["tokenizer_provenance_status"] == "manifest_verified"

        tpc = D.tokens_per_char(dataset, split, cache_dir=tmp_path)
        assert tpc == pytest.approx(meta["n_tokens"] / meta["n_chars_source"], rel=0.0, abs=1e-15)

        loader = D.make_dataloader(
            dataset,
            split,
            8,
            1,
            shuffle=False,
            drop_last=False,
            cache_dir=tmp_path,
            vocab_size=100277,
        )
        assert len(loader.dataset) >= 1


def test_early_shard_stop_and_batch_thread_determinism(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("tiktoken")

    rows = _sample_articles("wiki-en")
    shard_batches: Dict[str, List[Batch]] = {
        "shard-0.parquet": [([r[0] for r in rows[:25]], [r[1] for r in rows[:25]])],
        "shard-1.parquet": [([r[0] for r in rows[25:55]], [r[1] for r in rows[25:55]])],
        "shard-2.parquet": [([r[0] for r in rows[55:]], [r[1] for r in rows[55:]])],
    }
    routed = _expected_articles_by_split(
        "wiki-en",
        shard_batches,
        split_seed=3,
        val_permille=250,
        test_permille=250,
    )
    # Require tiny targets so shards 0 and 1 satisfy all three splits before shard 2.
    targets = {"train": 10, "validation": 10, "test": 10}
    assert all(len(routed[s]) >= 1 for s in builder.SPLITS)

    opened_a: List[str] = []
    _make_mock_shards("wiki-en", shard_batches, monkeypatch, opened=opened_a)
    dir_a = tmp_path / "a"
    sum_a = builder.build(
        dataset="wiki-en",
        cache_dir=dir_a,
        token_dtype="int32",
        target_tokens=targets,
        split_seed=3,
        val_permille=250,
        test_permille=250,
        batch_rows=1,
        num_threads=1,
    )
    assert "shard-2.parquet" not in opened_a

    opened_b: List[str] = []
    _make_mock_shards("wiki-en", shard_batches, monkeypatch, opened=opened_b)
    dir_b = tmp_path / "b"
    sum_b = builder.build(
        dataset="wiki-en",
        cache_dir=dir_b,
        token_dtype="int32",
        target_tokens=targets,
        split_seed=3,
        val_permille=250,
        test_permille=250,
        batch_rows=5,
        num_threads=2,
    )
    assert opened_a == opened_b
    assert sum_a["shards_read"] == sum_b["shards_read"]

    for split in builder.SPLITS:
        t_a = D.load_cached_tokens("wiki-en", split, cache_dir=dir_a)
        t_b = D.load_cached_tokens("wiki-en", split, cache_dir=dir_b)
        assert torch.equal(t_a, t_b)
        meta_a = json.loads(
            Path(str(D.cache_path("wiki-en", split, cache_dir=dir_a)) + ".meta.json").read_text(encoding="utf-8")
        )
        meta_b = json.loads(
            Path(str(D.cache_path("wiki-en", split, cache_dir=dir_b)) + ".meta.json").read_text(encoding="utf-8")
        )
        assert meta_a == meta_b


def test_int64_build_and_force_rebuild(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("tiktoken")

    rows = _sample_articles("wiki-en")
    shard_batches: Dict[str, List[Batch]] = {
        "shard-0.parquet": [([r[0] for r in rows], [r[1] for r in rows])],
    }
    opened: List[str] = []
    _make_mock_shards("wiki-en", shard_batches, monkeypatch, opened=opened)
    targets = {"train": 10, "validation": 10, "test": 10}

    builder.build(
        dataset="wiki-en",
        cache_dir=tmp_path,
        token_dtype="int64",
        target_tokens=targets,
        split_seed=0,
        val_permille=250,
        test_permille=250,
        batch_rows=16,
        num_threads=1,
    )
    for split in builder.SPLITS:
        tok = D.load_cached_tokens("wiki-en", split, cache_dir=tmp_path)
        assert tok.dtype == torch.int64
        D.make_dataloader("wiki-en", split, 4, 1, shuffle=False, drop_last=False, cache_dir=tmp_path, vocab_size=100277)

    # Second call with force=False must refuse BEFORE opening any shard or altering bytes.
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    opened.clear()
    with pytest.raises(SystemExit, match="already exists"):
        builder.build(
            dataset="wiki-en",
            cache_dir=tmp_path,
            force=False,
            token_dtype="int32",
            target_tokens=targets,
            split_seed=0,
            val_permille=250,
            test_permille=250,
        )
    assert opened == []
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before

    # force=True rebuilds cleanly in int32 and refreshes provenance manifests.
    builder.build(
        dataset="wiki-en",
        cache_dir=tmp_path,
        force=True,
        token_dtype="int32",
        target_tokens=targets,
        split_seed=0,
        val_permille=250,
        test_permille=250,
        batch_rows=16,
        num_threads=1,
    )
    for split in builder.SPLITS:
        assert D.load_cached_tokens("wiki-en", split, cache_dir=tmp_path).dtype == torch.int32
        assert D.cache_source_identity("wiki-en", split, cache_dir=tmp_path)["tokenizer_provenance_status"] == (
            "manifest_verified"
        )


def test_refuses_existing_bin_cache_and_invalid_arguments(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opened: List[str] = []
    _make_mock_shards("wiki-en", {"shard-0.parquet": []}, monkeypatch, opened=opened)

    # Non-cl100k dataset
    with pytest.raises(SystemExit, match="cl100k"):
        builder.build(dataset="wikitext-103", cache_dir=tmp_path)

    # Invalid dtype, permille, targets, batch_rows, num_threads, split_seed
    with pytest.raises(ValueError, match="token_dtype"):
        builder.build(dataset="wiki-en", cache_dir=tmp_path, token_dtype="int16")
    with pytest.raises(ValueError, match="val_permille"):
        builder.build(dataset="wiki-en", cache_dir=tmp_path, val_permille=0)
    with pytest.raises(ValueError, match="test_permille"):
        builder.build(dataset="wiki-en", cache_dir=tmp_path, test_permille=0)
    with pytest.raises(ValueError, match="< 1000"):
        builder.build(dataset="wiki-en", cache_dir=tmp_path, val_permille=600, test_permille=400)
    with pytest.raises(ValueError, match="target_tokens"):
        builder.build(dataset="wiki-en", cache_dir=tmp_path, target_tokens={"train": 0, "validation": 1, "test": 1})
    with pytest.raises(ValueError, match="target_tokens"):
        builder.build(dataset="wiki-en", cache_dir=tmp_path, target_tokens={"train": True, "validation": 1, "test": 1})
    with pytest.raises(ValueError, match="target_tokens"):
        builder.build(dataset="wiki-en", cache_dir=tmp_path, target_tokens={"train": 10})
    with pytest.raises(ValueError, match="batch_rows"):
        builder.build(dataset="wiki-en", cache_dir=tmp_path, batch_rows=0)
    with pytest.raises(ValueError, match="num_threads"):
        builder.build(dataset="wiki-en", cache_dir=tmp_path, num_threads=0)
    with pytest.raises(ValueError, match="split_seed"):
        builder.build(dataset="wiki-en", cache_dir=tmp_path, split_seed=True)  # type: ignore[arg-type]

    # Existing .bin cache refuses before opening any shard.
    bin_path = D.cache_path("wiki-en", "validation", suffix="bin", cache_dir=tmp_path)
    bin_path.write_bytes(b"\x00\x00\x00\x00")
    with pytest.raises(SystemExit, match="already exists"):
        builder.build(dataset="wiki-en", cache_dir=tmp_path, force=False)
    assert opened == []


def test_exhausted_shards_raises_without_writing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("tiktoken")

    out_dir = tmp_path / "never_created"
    _make_mock_shards(
        "wiki-en",
        {"shard-0.parquet": [(["a1", "a2"], ["Short text one.", "Short text two."])]},
        monkeypatch,
    )
    with pytest.raises(RuntimeError, match="exhausted"):
        builder.build(
            dataset="wiki-en",
            cache_dir=out_dir,
            target_tokens={"train": 10_000, "validation": 10_000, "test": 10_000},
            val_permille=250,
            test_permille=250,
            batch_rows=4,
            num_threads=1,
        )
    assert not out_dir.exists()
