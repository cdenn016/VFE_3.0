r"""Build ``cl100k_base`` Wikipedia token caches (``wiki-en``, ``wiki-ja``, ``wiki-ar``) consumed by ``vfe3.data.datasets``.

Produces, in the shared cache directory (default ``~/.cache/tokenized_cache``), for ``DATASET``:

  ``{DATASET}_{train,validation,test}_tiktoken_cl100k_tokens.pt``   1-D id stream in ``TOKEN_DTYPE`` (``int32`` default)
  ``..._tokens.pt.meta.json``                                       per-split build provenance and counts
  ``..._tokens.pt.provenance.json``                                 per-split tokenizer-provenance manifest

The source is the pinned Hugging Face ``wikimedia/wikipedia`` Parquet dump at ``DATASET_REVISION`` (verified
2026-12-24: ``20231101.en`` has 41 shards, ``20231101.ja`` has 15 shards, ``20231101.ar`` has 7 shards, each with
columns ``id``, ``url``, ``title``, ``text``). Shards are streamed in order via ``pyarrow.parquet.ParquetFile`` and
stop as soon as all three splits meet ``TARGET_TOKENS``, so building a WikiText-103-scale 125M-token training cache
downloads only the first shard or two rather than the full 11.6 GB English dump.

Recipe: normalize each row's ``text`` with ``strip()`` and drop empty rows; deduplicate by article ``id`` (falling
back to ``f"row:{global_row_idx}"`` when ``id`` is missing or empty) so no article repeats or crosses splits; assign
each article deterministically to ``validation`` (bucket ``< VAL_PERMILLE``), ``test`` (bucket
``< VAL_PERMILLE + TEST_PERMILLE``), or ``train`` via

.. math::
    \mathrm{bucket} = \mathrm{blake2b}_{64}\!\left(\text{f"\{split\_seed\}:\{dataset\}:\{article\_key\}"}\right) \bmod 1000;

join each split's accepted articles with ``"\n\n"`` (no trailing separator after the last article); and encode with
tiktoken's ``cl100k_base`` ``encode_ordinary`` (never emitting special tokens >= 100256, where ``cl100k_base`` has
unassigned ids). Because each normalized article starts and ends with non-whitespace, encoding ``article + "\n\n"``
independently and replacing the last article's chunk with ``encode_ordinary(last_article)`` yields the exact same
token stream as encoding ``"\n\n".join(articles)`` in one call.

Click-to-run: edit the constants below and run ``python build_wiki_cl100k_cache.py`` (no CLI argument parsing).
Existing caches (``.pt`` or ``.bin``) for any split are refused before downloading unless ``FORCE = True``.
Each split's metadata and payload are published atomically, stale provenance manifests are removed before replacing
a payload, and fresh manifests are written after each payload so ``cache_source_identity`` reports
``tokenizer_provenance_status="manifest_verified"``.
"""

import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Mapping, Optional, Tuple

import numpy as np
import torch

from vfe3.data.datasets import (
    cache_path,
    default_cache_dir,
    publish_cache_provenance,
    tiktoken_encoding_name,
)

# ---- click-to-run settings --------------------------------------------------------------------
DATASET: str = "wiki-en"                  # "wiki-en" | "wiki-ja" | "wiki-ar"
CACHE_DIR: Optional[Path] = None          # None -> ~/.cache/tokenized_cache
FORCE: bool = False                       # True overwrites existing caches (new payload digests: no resume across it)
TOKEN_DTYPE: str = "int32"                # "int32" (default; half the page cache) | "int64"
TARGET_TOKENS: Dict[str, int] = {
    "train": 125_000_000,                 # matches WikiText-103 scale & exceeds 15k*8192 = 122.88M one-epoch budget
    "validation": 500_000,
    "test": 500_000,
}
SPLIT_SEED: int = 0
VAL_PERMILLE: int = 5                     # 0.5% of articles -> validation
TEST_PERMILLE: int = 5                    # 0.5% of articles -> test (remaining 99.0% -> train)
BATCH_ROWS: int = 512                     # Parquet streaming batch size
NUM_THREADS: int = min(8, os.cpu_count() or 4)

DATASET_ID: str = "wikimedia/wikipedia"
DATASET_REVISION: str = "b04c8d1ceb2f5cd4588862100d08de323dccfbaa"
CORPUS_CONFIGS: Dict[str, Tuple[str, int]] = {
    "wiki-en": ("20231101.en", 41),
    "wiki-ja": ("20231101.ja", 15),
    "wiki-ar": ("20231101.ar", 7),
}
SPLITS: Tuple[str, ...] = ("train", "validation", "test")
TOKEN_DTYPES: Tuple[str, ...] = ("int32", "int64")
ARTICLE_JOINT: str = "\n\n"
RECIPE: str = (
    "rows in shard order, text stripped and empty rows dropped, deduplicated by article id; "
    "article-disjoint split by blake2b_64('{split_seed}:{dataset}:{{article_key}}') % 1000 "
    "(validation < {val_permille}, test < {val_plus_test}, else train); "
    "each split joined with '\\n\\n' and encoded with tiktoken cl100k_base encode_ordinary "
    "(no special tokens)"
)


def shard_files(dataset: str) -> Tuple[str, ...]:
    r"""Return the ordered Parquet shard paths inside ``DATASET_ID`` for ``dataset``."""
    if dataset not in CORPUS_CONFIGS:
        raise SystemExit(
            f"DATASET={dataset!r} is not a supported cl100k Wikipedia corpus; "
            f"expected one of {tuple(CORPUS_CONFIGS)}"
        )
    config_name, n_shards = CORPUS_CONFIGS[dataset]
    return tuple(f"{config_name}/train-{i:05d}-of-{n_shards:05d}.parquet" for i in range(n_shards))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _code_sha256() -> str:
    r"""Hash this script so each cache records which implementation produced it."""
    return _sha256_file(Path(__file__).resolve())


def _download(file_name: str) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(DATASET_ID, file_name, repo_type="dataset", revision=DATASET_REVISION))


def _iter_shard_batches(
    file_name: str,
    *,
    batch_rows: int = BATCH_ROWS,
) -> Iterator[Tuple[List[Optional[str]], List[Optional[str]]]]:
    r"""Stream ``(ids, texts)`` batches from one Parquet shard without loading the whole shard into memory."""
    import pyarrow.parquet as pq

    parquet = pq.ParquetFile(_download(file_name))
    for batch in parquet.iter_batches(batch_size=batch_rows, columns=["id", "text"]):
        yield batch.column("id").to_pylist(), batch.column("text").to_pylist()


def _normalize_article(raw_text: object) -> Optional[str]:
    r"""Return stripped article text, or ``None`` if not a non-empty string."""
    if not isinstance(raw_text, str):
        return None
    text = raw_text.strip()
    return text if text else None


def _assign_split(
    dataset: str,
    article_key: str,
    *,
    split_seed: int,
    val_permille: int,
    test_permille: int,
) -> str:
    r"""Deterministically assign ``article_key`` to ``validation``, ``test``, or ``train``."""
    payload = f"{split_seed}:{dataset}:{article_key}".encode("utf-8")
    bucket = int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little") % 1000
    if bucket < val_permille:
        return "validation"
    if bucket < val_permille + test_permille:
        return "test"
    return "train"


def _to_stored_array(ids: List[int], token_dtype: str) -> np.ndarray:
    r"""Convert a token-id list to ``int32`` or ``int64``, verifying bounds for ``int32``."""
    arr = np.asarray(ids, dtype=np.int64)
    if token_dtype == "int32":
        if arr.size and (int(arr.min()) < 0 or int(arr.max()) >= 2 ** 31):
            raise ValueError(
                f"token ids span [{int(arr.min())}, {int(arr.max())}], outside int32; "
                f"use TOKEN_DTYPE='int64'"
            )
        return arr.astype(np.int32)
    return arr


def _atomic_publish(target: Path, write: Callable[[Path], None]) -> None:
    r"""Write via a sibling temporary file, then atomically replace ``target``."""
    handle, temporary = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    os.close(handle)
    try:
        write(Path(temporary))
        os.replace(temporary, target)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def _validate_target_tokens(target_tokens: Mapping[str, int]) -> Dict[str, int]:
    if set(target_tokens.keys()) != set(SPLITS):
        raise ValueError(f"target_tokens must define exact splits {SPLITS}, got {tuple(target_tokens.keys())}")
    validated: Dict[str, int] = {}
    for split in SPLITS:
        val = target_tokens[split]
        if type(val) is not int or val <= 0:
            raise ValueError(f"target_tokens[{split!r}] must be a positive int, got {val!r}")
        validated[split] = val
    return validated


def build(
    *,
    dataset: Optional[str] = None,
    cache_dir: Optional[Path] = None,
    force: bool = False,
    token_dtype: Optional[str] = None,
    target_tokens: Optional[Mapping[str, int]] = None,
    split_seed: Optional[int] = None,
    val_permille: Optional[int] = None,
    test_permille: Optional[int] = None,
    batch_rows: Optional[int] = None,
    num_threads: Optional[int] = None,
) -> Dict[str, object]:
    r"""Stream ``dataset`` shards from Hugging Face, build article-disjoint ``cl100k_base`` caches, return summary.

    Validation and existing-cache refusal run before downloading any shard. Each split's stream stops at the first
    article that brings its finalized token count (after dropping the trailing ``"\n\n"`` separator) to at least
    ``target_tokens[split]``.
    """
    dataset = DATASET if dataset is None else dataset
    if dataset not in CORPUS_CONFIGS or tiktoken_encoding_name(dataset) != "cl100k_base":
        raise SystemExit(
            f"DATASET={dataset!r} is not a supported cl100k Wikipedia corpus; "
            f"expected one of {tuple(CORPUS_CONFIGS)}"
        )

    token_dtype = TOKEN_DTYPE if token_dtype is None else token_dtype
    if token_dtype not in TOKEN_DTYPES:
        raise ValueError(f"token_dtype must be one of {TOKEN_DTYPES}, got {token_dtype!r}")

    targets_tok = _validate_target_tokens(TARGET_TOKENS if target_tokens is None else target_tokens)

    split_seed = SPLIT_SEED if split_seed is None else split_seed
    if type(split_seed) is not int:
        raise ValueError(f"split_seed must be an int, got {split_seed!r}")

    val_permille = VAL_PERMILLE if val_permille is None else val_permille
    test_permille = TEST_PERMILLE if test_permille is None else test_permille
    if type(val_permille) is not int or val_permille <= 0:
        raise ValueError(f"val_permille must be a positive int, got {val_permille!r}")
    if type(test_permille) is not int or test_permille <= 0:
        raise ValueError(f"test_permille must be a positive int, got {test_permille!r}")
    if val_permille + test_permille >= 1000:
        raise ValueError(
            f"val_permille + test_permille must be < 1000, got {val_permille} + {test_permille}"
        )

    batch_rows = BATCH_ROWS if batch_rows is None else batch_rows
    if type(batch_rows) is not int or batch_rows <= 0:
        raise ValueError(f"batch_rows must be a positive int, got {batch_rows!r}")

    num_threads = NUM_THREADS if num_threads is None else num_threads
    if type(num_threads) is not int or num_threads <= 0:
        raise ValueError(f"num_threads must be a positive int, got {num_threads!r}")

    root = default_cache_dir() if cache_dir is None else Path(cache_dir)
    targets: Dict[str, Path] = {split: cache_path(dataset, split, suffix="pt", cache_dir=root) for split in SPLITS}
    existing: List[str] = []
    for split in SPLITS:
        pt = targets[split]
        bn = cache_path(dataset, split, suffix="bin", cache_dir=root)
        if pt.exists():
            existing.append(str(pt))
        elif bn.exists():
            existing.append(str(bn))
    if existing and not force:
        raise SystemExit(f"{', '.join(existing)} already exists; set FORCE = True to rebuild")

    import tiktoken

    encoding = tiktoken.get_encoding("cl100k_base")
    config_name, _n_shards = CORPUS_CONFIGS[dataset]
    shards = shard_files(dataset)
    np_dtype = np.int32 if token_dtype == "int32" else np.int64

    chunks: Dict[str, List[np.ndarray]] = {split: [] for split in SPLITS}
    n_tokens: Dict[str, int] = {split: 0 for split in SPLITS}
    n_chars: Dict[str, int] = {split: 0 for split in SPLITS}
    n_articles: Dict[str, int] = {split: 0 for split in SPLITS}
    last_text: Dict[str, Optional[str]] = {split: None for split in SPLITS}
    last_chunk_len: Dict[str, int] = {split: 0 for split in SPLITS}
    split_done: Dict[str, bool] = {split: False for split in SPLITS}

    seen_ids: set[str] = set()
    global_row_idx = 0
    shards_read = 0

    print(
        f"[1/2] streaming {dataset} ({DATASET_ID} / {config_name} @ {DATASET_REVISION[:8]}) "
        f"with targets {targets_tok} ...",
        flush=True,
    )

    for shard_name in shards:
        if all(split_done.values()):
            break
        shards_read += 1
        print(f"      reading shard {shards_read}/{len(shards)}: {shard_name}", flush=True)
        for raw_ids, raw_texts in _iter_shard_batches(shard_name, batch_rows=batch_rows):
            if all(split_done.values()):
                break
            pending: Dict[str, List[str]] = {split: [] for split in SPLITS if not split_done[split]}
            for raw_id, raw_text in zip(raw_ids, raw_texts):
                row_idx = global_row_idx
                global_row_idx += 1
                text = _normalize_article(raw_text)
                if text is None:
                    continue
                if raw_id is None or str(raw_id) == "":
                    article_key = f"row:{row_idx}"
                else:
                    article_key = str(raw_id)
                if article_key in seen_ids:
                    continue
                seen_ids.add(article_key)
                split = _assign_split(
                    dataset,
                    article_key,
                    split_seed=split_seed,
                    val_permille=val_permille,
                    test_permille=test_permille,
                )
                if not split_done[split]:
                    pending[split].append(text)

            for split, texts in pending.items():
                if not texts or split_done[split]:
                    continue
                encoded_batch = encoding.encode_ordinary_batch(
                    [t + ARTICLE_JOINT for t in texts],
                    num_threads=num_threads,
                )
                for text, ids in zip(texts, encoded_batch):
                    arr = _to_stored_array(ids, token_dtype)
                    chunks[split].append(arr)
                    n_tokens[split] += int(arr.size)
                    n_chars[split] += len(text) + len(ARTICLE_JOINT)
                    n_articles[split] += 1
                    last_text[split] = text
                    last_chunk_len[split] = int(arr.size)
                    if n_tokens[split] >= targets_tok[split]:
                        trimmed_len = len(encoding.encode_ordinary(text))
                        if n_tokens[split] - int(arr.size) + trimmed_len >= targets_tok[split]:
                            split_done[split] = True
                            break

    # Verify every split met its target before creating cache_dir or writing anything.
    incomplete = {
        split: (n_tokens[split], targets_tok[split])
        for split in SPLITS
        if not split_done[split] or n_articles[split] == 0 or last_text[split] is None
    }
    if incomplete:
        details = ", ".join(f"{split}={got:,}<{want:,}" for split, (got, want) in incomplete.items())
        raise RuntimeError(
            f"exhausted all {len(shards)} shard(s) of {DATASET_ID}/{config_name} before reaching "
            f"target_tokens ({details}); no cache files were written"
        )

    # Finalize each split by stripping the trailing ARTICLE_JOINT from its last article.
    root.mkdir(parents=True, exist_ok=True)
    code_sha = _code_sha256()
    recipe_str = RECIPE.format(
        split_seed=split_seed,
        dataset=dataset,
        val_permille=val_permille,
        val_plus_test=val_permille + test_permille,
    )
    summary: Dict[str, object] = {
        "dataset": dataset,
        "mode": "build",
        "dataset_id": DATASET_ID,
        "dataset_config": config_name,
        "dataset_revision": DATASET_REVISION,
        "token_dtype": token_dtype,
        "target_tokens": dict(targets_tok),
        "split_seed": split_seed,
        "val_permille": val_permille,
        "test_permille": test_permille,
        "shards_read": shards_read,
        "recipe": recipe_str,
        "code_sha256": code_sha,
        "splits": {},
    }

    print("[2/2] writing token caches and provenance manifests ...", flush=True)
    for split in SPLITS:
        split_chunks = chunks[split]
        final_text = last_text[split]
        assert final_text is not None
        removed_len = last_chunk_len[split]
        trimmed_arr = _to_stored_array(encoding.encode_ordinary(final_text), token_dtype)
        split_chunks[-1] = trimmed_arr
        final_tokens = n_tokens[split] - removed_len + int(trimmed_arr.size)
        final_chars = n_chars[split] - len(ARTICLE_JOINT)
        if final_tokens < targets_tok[split]:
            raise RuntimeError(
                f"finalized {split} stream has {final_tokens:,} tokens < target {targets_tok[split]:,}"
            )
        stored = np.concatenate(split_chunks) if split_chunks else np.empty(0, dtype=np_dtype)
        chunks[split] = []
        del split_chunks
        if int(stored.size) != final_tokens:
            raise AssertionError(
                f"{split}: concatenated {stored.size} tokens != expected {final_tokens}"
            )

        target = targets[split]
        meta = {
            "schema_version": 1,
            "dataset": dataset,
            "dataset_id": DATASET_ID,
            "dataset_config": config_name,
            "dataset_revision": DATASET_REVISION,
            "split": split,
            "tokenizer": "tiktoken_cl100k",
            "tokenizer_encoding": "cl100k_base",
            "token_dtype": token_dtype,
            "n_articles": n_articles[split],
            "n_tokens": final_tokens,
            "n_chars_source": final_chars,
            "tokens_per_char": (float(final_tokens) / final_chars) if final_chars else None,
            "target_tokens": targets_tok[split],
            "split_seed": split_seed,
            "val_permille": val_permille,
            "test_permille": test_permille,
            "shards_read": shards_read,
            "recipe": recipe_str,
            "code_sha256": code_sha,
        }
        meta_text = json.dumps(meta, sort_keys=True, separators=(",", ":"))
        _atomic_publish(Path(str(target) + ".meta.json"), lambda path: path.write_text(meta_text, encoding="utf-8"))
        # Remove any stale provenance manifest before replacing the payload, then publish the new one.
        Path(str(target) + ".provenance.json").unlink(missing_ok=True)
        _atomic_publish(target, lambda path: torch.save(torch.from_numpy(stored), path))
        del stored
        manifest = publish_cache_provenance(dataset, split, cache_dir=root)
        summary["splits"][split] = {
            "status": "written",
            "n_articles": n_articles[split],
            "n_tokens": final_tokens,
            "n_chars_source": final_chars,
            "tokens_per_char": meta["tokens_per_char"],
            "path": str(target),
            "provenance": str(manifest),
        }
        print(
            f"      {split:10s}: wrote {final_tokens:>11,} tokens over {n_articles[split]:>7,} articles "
            f"({final_chars:>11,} chars, tpc={meta['tokens_per_char']:.6f})",
            flush=True,
        )

    return summary


def main() -> int:
    r"""Click-to-run entry point: build ``DATASET`` using the module-level settings."""
    summary = build(
        dataset=DATASET,
        cache_dir=CACHE_DIR,
        force=FORCE,
        token_dtype=TOKEN_DTYPE,
        target_tokens=TARGET_TOKENS,
        split_seed=SPLIT_SEED,
        val_permille=VAL_PERMILLE,
        test_permille=TEST_PERMILLE,
        batch_rows=BATCH_ROWS,
        num_threads=NUM_THREADS,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
