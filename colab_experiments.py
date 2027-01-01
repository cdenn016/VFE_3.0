r"""Click-to-run Google Colab RTX PRO 6000 experiment suite runner for VFE_3.0.

Edit ``CONFIG`` below and run ``python colab_experiments.py`` (no CLI argument parsing).
The Colab notebook ``colab_rtx6000.ipynb`` may override selected keys through environment
variables (``VFE3_COLAB_SUITE``, ``VFE3_COLAB_DRIVE_DIR``, ``VFE3_COLAB_LOCAL_DIR``,
``VFE3_COLAB_DRY_RUN``, ``VFE3_COLAB_REQUIRE_CLEAN_GIT``, ``VFE3_COLAB_SECOND_CORPUS``,
``VFE3_COLAB_POSTHOC_CHECKPOINTS``) without modifying this file.

Suites
------
* ``"posthoc_f1_f4"``        : Role-wise frame interventions (``F1_embed``..``F4_decode``)
                               + shared-protocol rescore on saved checkpoints.
* ``"tier1_nongroup"``       : 3-seed ``paper_arms`` base protocol running two exact
                               parameter-matched (1:1 with ``evaluated``) non-group controls
                               (``nongroup_affine_signed``, ``nongroup_lowrank_pair``), the
                               unconstrained two-matrix control (``nongroup_affine_pair``),
                               its size control ``group_type_bias`` (group frames plus a per-type MLP hidden
                               bias of the second frame table's size), and the paired ``evaluated`` reference arm.
* ``"tier1_covariant_rest"`` : 3-seed ``paper_arms`` ``REST``-tier covariant arms
                               (``block_family_reference`` strictly covariant stack,
                               ``block_family_cholesky`` frame-free twin,
                               ``reference_block``, and ``intertwiner_block``) built directly
                               via ``paper_arms.resolve_arm``.
* ``"tier1_corpora"``        : Clean-git 3-seed core 4-arm suite (``evaluated``,
                               ``mean_distance``, ``tf_matched_total``,
                               ``tf_type_table_alibi_opt``) on ``wikitext-103-word-eos`` and
                               a second corpus (``wiki-en`` or ``wiki-ja``).
* ``"posthoc_h6_h7"``        : Routing interventions on saved checkpoints for H6 (every row keeps
                               its ``k`` largest weights) and H7 (one head silenced, or two heads
                               exchanging their weights), :mod:`vfe3.posthoc.head_routing`.
* ``"posthoc_h8"``           : Triangle holonomy of the edge-dependent links of saved checkpoints for H8
                               (the Frobenius defect of the edge loop, zero on the pure-gauge control),
                               :mod:`vfe3.posthoc.edge_holonomy`. Auto-discovery takes the completed
                               edge-link arms of ``RECEIVER_LINK_ARMS``.
* ``"tier1_receiver_links"`` : 3-seed ``paper_arms`` base protocol for H5 (``minimal_agent``, the
                               derived receiver) and H8 (``edges_pure_gauge`` and
                               ``edges_lowrank_cap3`` edge-dependent links, the rank-8 control
                               ``edges_pure_gauge_r8`` that matches the curved arm's parameter count,
                               and the curved arm at a second cap, ``edges_lowrank_cap1``), and H5 with the
                               covariance carried between layers (``evaluated_propagated`` and
                               ``minimal_agent_propagated``), and H5 with each head's exact posterior
                               (``minimal_agent_exact``), each paired with the ``evaluated``
                               reference; ``receiver_links_arms`` selects the arms.
* ``"tier1_deconfound"``     : 3-seed ``paper_arms`` base protocol removing the H3 and H4 confounds of the
                               2026-12-26 audit (``DECONFOUND_ARMS``): ``evaluated_row_min`` and
                               ``mean_distance_row_min`` (``routing_kl_max_reference="row_min"``, so no
                               row routes by the prior alone), and ``evaluated_adamw`` and
                               ``block_family_adamw`` (the AdamW table step of the covariant stack
                               ``block_family_reference``). Optional config keys: ``deconfound_arms``
                               (default: all four) and ``deconfound_h3_decode_covariance`` (default None,
                               the base decoder; e.g. ``"constant"`` in both H3 arms).
* ``"tier1_covariant_pairs"``: 3-seed ``paper_arms`` base protocol comparing group frames with frame pairs on
                               the strictly covariant stack (``COVARIANT_PAIR_ARMS`` over ``COVARIANT_STACK``):
                               ``covariant_group``, ``covariant_full_pair``, its size control
                               ``covariant_group_type_bias``, ``covariant_signed_pair`` (equal size, round
                               trip tied to the frame), and ``covariant_group_affine`` (the signed pair's write
                               map and chart with the inverse read map). Optional config key:
                               ``covariant_pair_arms`` (default: all five). The arms set the covariant keys
                               directly, because the ``fully_gauge_covariant`` switch replaces a frame pair with
                               group frames.
* ``"tier1_two_sided_table"``: 3-seed ``paper_arms`` base protocol for one conventional transformer
                               (``tf_type_table_rw_alibi_opt``): the per-type table applied as the token frames
                               are (read through :math:`\exp(-X_v)`, written through :math:`\exp(X_v)`) at the
                               optimizer settings of the tuned read-only table arm, which neither
                               ``paper_arms`` row has together.
* ``"tier1_linear_decoder"`` : 3-seed ``paper_arms`` base protocol for the ``linear_decoder`` arm
                               (``decode_mode="linear"``): the frame model with the baseline's decoder family.
* ``"tier2_2512_controls"``  : Matched controls on the ``25.12`` (K=192, 8L, 120k) run:
                               ``2512_decode_constant`` (``decode_covariance="constant"``),
                               ``2512_chart_affine`` (``content_link_chart="affine"``), and
                               ``2512_no_residual`` (``attention_residual=False``).
* ``"all"``                  : Runs all training suites in Tier 1 -> Tier 2 order.

Disconnect resilience & Drive FUSE safety
-----------------------------------------
* Training always writes to fast local SSD (``local_work_dir``: ``/content/vfe3_work`` on
  Colab, ``./vfe3_runs/colab_work`` locally) to avoid Google Drive FUSE fsync/lock issues.
* VFE runs checkpoint every ``checkpoint_interval`` steps (default 3,000, keeping the latest),
  and a background watcher syncs each newly written checkpoint plus metadata into
  ``<drive_sync_dir>/<suite>/<arm_slug>/_in_progress_<label>/``.
* On relaunch, runs with both ``summary.json`` (finite test CE) and ``test_results.json`` in
  ``drive_sync_dir`` or ``local_work_dir`` are skipped automatically; interrupted VFE runs
  resume automatically from the latest synced checkpoint on Drive (staged to local SSD first).
* After every completed run, ``colab_manifest.json`` and ``colab_summary.md`` (including
  paired ``Delta CE +/- SE`` and paper-ready LaTeX ``booktabs`` rows) are rewritten locally
  and synced to Google Drive.
"""

from __future__ import annotations

import os

# Enforce headless matplotlib backend before any plotting or vfe3 import.
os.environ.setdefault("MPLBACKEND", "Agg")

import copy
import dataclasses
import json
import logging
import math
import re
import shutil
import subprocess
import sys
import threading
import time
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

ROOT = Path(__file__).resolve().parent

# ================================================================================================
# CLICK-TO-RUN CONFIGURATION (edit here; no CLI parsing)
# ================================================================================================

CONFIG: Dict[str, Any] = {
    "suite": "tier1_nongroup",           # "posthoc_f1_f4" | "posthoc_h6_h7" | "posthoc_h8" | "tier1_nongroup"
                                         # | "tier1_covariant_rest" | "tier1_corpora" | "tier1_receiver_links"
                                         # | "tier2_2512_controls" | "all"
    "dry_run": False,                    # True: validate all configs & print param counts without training
    "require_clean_git": True,           # True: refuse JMLR training runs on a dirty git tree
    "seeds": [6, 23, 54],                # Model seeds for Tier 1 suites
    "data_seeds": [3, 23, 54],           # Data-order seeds paired 1:1 with `seeds`
    "tier2_seeds": [(6, 3)],             # (seed, data_seed) pairs for Tier 2 (25.12 K=192 120k controls)
    "include_evaluated_ref": True,       # In tier1_nongroup: also include paired `evaluated` reference arm
    "second_corpus": "wiki-en",          # Second corpus in tier1_corpora: "wiki-en" | "wiki-ja" | None
    "corpora_budget": "base_protocol",   # "base_protocol" (15k steps) | "one_epoch"
    "checkpoint_interval": 3000,         # Periodic resumable VFE checkpoint cadence (synced to Drive)
    "checkpoint_sync_poll_s": 30.0,      # Background checkpoint-sync poll period in seconds
    "local_work_dir": None,              # None -> /content/vfe3_work on Colab, else ./vfe3_runs/colab_work
    "drive_sync_dir": None,              # None -> /content/drive/MyDrive/vfe3_colab_runs if Drive mounted
    "device": None,                      # None -> cuda when available else cpu
    "baseline_overrides": {"lr": 3e-3},  # Matches paper_arms.py October 6 validation choice
    "posthoc_checkpoints": [],           # Explicit run dirs for posthoc_f1_f4; empty -> auto-discover on Drive
    "posthoc_split": "validation",       # Split for F1-F4 interventions ("validation" | "test")
    "posthoc_rescore_split": "test",     # Split for shared-protocol rescore ("test" | "validation")
    "posthoc_max_seq_len": 256,          # Shared context window for protocol rescore
    "posthoc_eval_stride": 64,           # Shared eval stride for protocol rescore
    "posthoc_k_values": (1, 2, 4, 8, 16, 32),  # posthoc_h6_h7: the H6 truncations (rows keep their k largest weights)
    "posthoc_max_windows": 512,          # posthoc_h6_h7: evenly spaced evaluation windows; None = the whole split
    "posthoc_h8_windows": 64,            # posthoc_h8: evenly spaced evaluation windows; None = the whole split
    "posthoc_h8_triangles": 256,         # posthoc_h8: sampled triangles per window and layer
    "receiver_links_arms": ("minimal_agent", "edges_pure_gauge", "edges_lowrank_cap3",
                            "edges_pure_gauge_r8", "edges_lowrank_cap1",
                            "evaluated_propagated", "minimal_agent_propagated",
                            "minimal_agent_exact"),                                      # tier1_receiver_links arms
}

TRAINING_SUITES: Tuple[str, ...] = (
    "tier1_nongroup",
    "tier1_covariant_rest",
    "tier1_corpora",
    "tier1_receiver_links",
    "tier1_deconfound",
    "tier1_covariant_pairs",
    "tier1_two_sided_table",
    "tier1_linear_decoder",
    "tier2_2512_controls",
)
POSTHOC_SUITES: Tuple[str, ...] = ("posthoc_f1_f4", "posthoc_h6_h7", "posthoc_h8")
VALID_SUITES: Tuple[str, ...] = (*POSTHOC_SUITES, *TRAINING_SUITES, "all")

# tier1_receiver_links: slug -> (label, overrides of the k128 base, note). The base already uses the exponential
# chart, covariance passthrough and four equal heads, so the H5 and H8 arms differ from ``evaluated`` in one setting.
# The two ``_propagated`` arms complete a 2x2 for H5 (learned output map or derived receiver, covariance kept or
# carried). Each carries the covariance to the next layer through the attention update and the LayerNorm
# pushforward (the block MLP still passes it through), and keeps the decoder on the encoded covariance, which is what
# the trained passthrough arms decode. Read the derived arm against the better of the two learned-map arms.
# ``minimal_agent_exact`` is ``minimal_agent`` with each head's exact posterior in place of the mean field.
_CARRIED_COVARIANCE: Dict[str, Any] = {"block_norm_covariance": "pushforward", "decode_covariance": "encoded"}
RECEIVER_LINK_ARMS: Dict[str, Tuple[str, Dict[str, Any], str]] = {
    "minimal_agent": (
        "H5: derived receiver (mean field, key tied to content, no O)",
        {"predictive_readout": "minimal_agent"},
        "predictive_readout='minimal_agent' (mean_field, one CAVI sweep); both arms keep the incoming covariance "
        "(predictive_covariance='passthrough'), so the arms differ in the receiver alone; 196,584 fewer "
        "context-processing parameters than evaluated",
    ),
    "edges_pure_gauge": (
        "H8: pure-gauge edge links (coboundary control)",
        {"content_link_edges": "pure_gauge"},
        "content_link_edges='pure_gauge' (G_ij = g_i e^L g_j^-1, rank content_link_edge_rank), amortized",
    ),
    # The parameter-matched control of edges_lowrank_cap3 (2026-12-23). At rank 4 the pure-gauge arm has a 512-parameter
    # site basis where the curved arm has a 65,536-parameter receiver map, so it is 65,024 edge parameters per layer
    # short of the curved arm, which beat it by 0.0206 nats. At rank 8 it has 132,096 per layer against 131,072.
    "edges_pure_gauge_r8": (
        "H8: pure-gauge edge links at rank 8 (coboundary control, parameter-matched to the curved arm)",
        {"content_link_edges": "pure_gauge", "content_link_edge_rank": 8},
        "content_link_edges='pure_gauge' at content_link_edge_rank=8 (G_ij = g_i e^L g_j^-1), amortized and uncapped "
        "as edges_pure_gauge is: 132,096 edge parameters per layer (site basis 128x8, sender map 1024x128) against "
        "131,072 for edges_lowrank_cap3 at rank 4, where edges_pure_gauge has 66,048",
    ),
    # Supersedes the slug "edges_lowrank" (2026-12-20): uncapped, seed 6 overflowed float32 twice (||B_j^T A_i|| = 54
    # in layer 0); capped at 30 on ||B_j^T A_i|| alone, the layer-0 links reached 1e13, the next routers saturated at
    # kl_max (seeds 6 and 23 finished at 38.86 and 35.41) and seed 54 overflowed at step 5783. Its Drive runs stay
    # under the old slug and are not H8 evidence.
    "edges_lowrank_cap3": (
        "H8: curved low-rank edge links, link exponent capped at 3 (||E|| <= e^3)",
        {"content_link_edges": "lowrank", "content_link_edge_max_norm": 3.0},
        "content_link_edges='lowrank' (G_ij = g_i e^L exp(c_ij A_i B_j^T), rank content_link_edge_rank), amortized, "
        "content_link_edge_max_norm=3 (c_ij = min(1, 3/max(||A_i B_j^T||, ||B_j^T A_i||)), so every link has "
        "||E_ij||_2 <= e^3, near the link sizes edges_pure_gauge reached unconstrained); EXPENSIVE",
    ),
    # A second cap for the curved arm (2026-12-23). At cap 3 every sampled edge of the three trained seeds is capped,
    # with exponent norms 74 to 95 times the cap at the median, so each link exponent has norm exactly 3 and the cap,
    # not training, sets the size of the edge-loop defect. A second cap reads the gain against that size.
    "edges_lowrank_cap1": (
        "H8: curved low-rank edge links, link exponent capped at 1 (||E|| <= e)",
        {"content_link_edges": "lowrank", "content_link_edge_max_norm": 1.0},
        "content_link_edges='lowrank' as edges_lowrank_cap3 with content_link_edge_max_norm=1 (c_ij = min(1, "
        "1/max(||A_i B_j^T||, ||B_j^T A_i||)), so every link has ||E_ij||_2 <= e); the parameter count of "
        "edges_lowrank_cap3; EXPENSIVE",
    ),
    "evaluated_propagated": (
        "H5: learned output map, covariance carried between layers",
        {"predictive_covariance": "moment_matched", **_CARRIED_COVARIANCE},
        "predictive_covariance='moment_matched' (the predictive kernel's covariance, residual included), "
        "block_norm_covariance='pushforward', decode_covariance='encoded'; the learned-map arm of the carried "
        "comparison; GPU memory and step time not yet measured",
    ),
    "minimal_agent_propagated": (
        "H5: derived receiver, covariance carried between layers",
        {"predictive_readout": "minimal_agent", "predictive_covariance": "spread_corrected", **_CARRIED_COVARIANCE},
        "predictive_readout='minimal_agent' (mean_field, one CAVI sweep) with predictive_covariance="
        "'spread_corrected' (the mean-field covariance plus the linearized spread between senders), "
        "block_norm_covariance='pushforward', decode_covariance='encoded'; the mean update rule is that of "
        "minimal_agent; GPU memory and step time not yet measured",
    ),
    "minimal_agent_exact": (
        "H5: derived receiver, exact posterior per head",
        {"predictive_readout": "minimal_agent", "minimal_agent_inference": "exact",
         "predictive_covariance_checkpoint": True},
        "predictive_readout='minimal_agent' with minimal_agent_inference='exact' (each head's exact posterior, heads "
        "combined by assumed-density filtering) and the covariance kept as in minimal_agent, so read it against "
        "minimal_agent for the mean-field approximation and against evaluated for H5; "
        "predictive_covariance_checkpoint=True recomputes the readout one layer at a time in backward, for GPU "
        "memory; GPU memory and step time not yet measured",
    ),
    "edges_lowrank_latent": (
        "H8: curved low-rank edge links with per-context receiver factors (uncapped)",
        {"content_link_edges": "lowrank", "content_link_latent": True},
        "content_link_edges='lowrank' with content_link_latent=True (MAP receiver factors); the exponent cap is not "
        "implemented with latent receivers, so this arm is uncapped and may overflow as the uncapped lowrank links "
        "did; EXPENSIVE",
    ),
}
# tier1_deconfound: slug -> (label, overrides of the k128 base, reference slug, note). Each pair removes one confound
# of the 2026-12-26 audit. H3: the base caps routing costs under routing_kl_max_reference='query_shifted', whose
# shift c_i + m_i is zero for mean_distance (vfe3/config.py), so the Gaussian-KL router is capped on shifted costs and
# mean_distance on raw ones; mean_distance clamped 52-67% of its costs at kl_max, and rows whose every cost was capped
# routed by the ALiBi prior alone (whole heads in every seed). Both H3 arms here cap under 'row_min'. H4: the
# covariant stack block_family_reference differs from evaluated in its family, its reference coordinates and its
# table step (AdamW where the base uses the Fisher step), so its gap to evaluated does not isolate covariance.
DECONFOUND_ARMS: Dict[str, Tuple[str, Dict[str, Any], Optional[str], str]] = {
    "evaluated_row_min": (
        "H3 reference: evaluated, row-min routing cap",
        {"routing_kl_max_reference": "row_min"},
        None,
        "routing_kl_max_reference='row_min' (D_ij - min_j D_ij clamped at kl_max) in place of the base's "
        "'query_shifted', the cap both H3 arms share, so no row routes by the prior alone; the reference of "
        "mean_distance_row_min",
    ),
    "mean_distance_row_min": (
        "H3: covariance-blind routing (mean distance), row-min routing cap",
        {"relational_routing": "mean_distance", "routing_kl_max_reference": "row_min"},
        "evaluated_row_min",
        "relational_routing='mean_distance' with routing_kl_max_reference='row_min'; differs from evaluated_row_min "
        "in the router alone",
    ),
    "evaluated_adamw": (
        "H4 reference: evaluated, AdamW table step",
        {"m_table_update_mode": "adamw"},
        None,
        "m_table_update_mode='adamw', the table step of block_family_reference and block_family_cholesky "
        "(tier1_covariant_rest); against evaluated it measures the table optimizer alone",
    ),
    "block_family_adamw": (
        "H4: head-block family in local coordinates, AdamW table step",
        {"family": "gaussian_block", "m_table_update_mode": "adamw"},
        "evaluated_adamw",
        "family='gaussian_block' with m_table_update_mode='adamw'; block_family_reference (tier1_covariant_rest, same "
        "table step) differs from it only in the reference coordinates of normalization, MLP and decoder, so that "
        "pair isolates the cost of the covariant stack",
    ),
}
_H3_DECONFOUND_ARMS: Tuple[str, ...] = ("evaluated_row_min", "mean_distance_row_min")
# tier1_covariant_pairs: the strictly covariant stack of block_family_reference, shared by every arm. In it a frame pair
# (A_v, B_v) reaches the model through the round trip P_v = B_v A_v and the reparameterized tables, and the layer is
# covariant under A -> g A, B -> B g^-1. It differs from block_family_reference in three keys: the two fixed-coordinate
# caps are off (a pair admits no frame-condition bound) and the routing cap reads row_min, so no row routes by the prior
# alone in one arm and not in the other.
COVARIANT_STACK: Dict[str, Any] = {
    "family": "gaussian_block",
    "block_coordinates": "reference",
    "decode_coordinates": "reference",
    "m_table_update_mode": "adamw",
    "sigma_max": None,
    "phi_frame_condition_max": None,
    "phi_mstep_max_matrix_norm": None,
    "routing_kl_max_reference": "row_min",
}
# slug -> (label, overrides on top of COVARIANT_STACK, reference slug, note). Listed in run order.
COVARIANT_PAIR_ARMS: Dict[str, Tuple[str, Dict[str, Any], Optional[str], str]] = {
    "covariant_group": (
        "Covariant stack: group frames (reference)",
        {},
        None,
        "frame_parameterization='group_exp' (B_v = A_v^-1, so P_v = I); the reference of the covariant pair arms",
    ),
    "covariant_full_pair": (
        "Covariant stack: unconstrained frame pair (A_v, B_v)",
        {"frame_parameterization": "nongroup_affine_pair"},
        "covariant_group",
        "frame_parameterization='nongroup_affine_pair' (free P_v = B_v A_v; adds +V*n_gen params)",
    ),
    "covariant_group_type_bias": (
        "Covariant stack: group frames plus per-type MLP hidden bias (size control)",
        {"per_type_hidden_bias": True},
        "covariant_group",
        "group frames with per_type_hidden_bias (V x n_gen, the size of the pair's second table) at the frame "
        "table's step size: the same parameter count as covariant_full_pair with no second frame map",
    ),
    "covariant_signed_pair": (
        "Covariant stack: signed frame pair (I + dA, I - dA)",
        {"frame_parameterization": "nongroup_affine_signed"},
        "covariant_group",
        "frame_parameterization='nongroup_affine_signed' (P_v = I - dA_v^2, tied to the frame; the parameter count "
        "of covariant_group)",
    ),
    "covariant_group_affine": (
        "Covariant stack: group frames in the affine chart (I + dA, (I + dA)^-1)",
        {"frame_parameterization": "group_affine"},
        "covariant_group",
        "frame_parameterization='group_affine' (P_v = I; the signed pair's write map, chart and parameter count with "
        "the inverse read map): separates the signed pair's frame pair from its chart",
    ),
}
SECOND_CORPORA: Tuple[str, ...] = ("wiki-en", "wiki-ja")

# Reference headline PPL of the 25.12 K=192 8L 120k baseline run (used for paired Delta CE in tier2).
REF_2512_TEST_PPL: float = 25.12
REF_2512_TEST_CE: float = math.log(REF_2512_TEST_PPL)

# ================================================================================================
# SELF-CONTAINED BASE CONFIGURATIONS (verbatim from archived reference runs so Colab needs no run archive)
# ================================================================================================

# Verbatim from config.json of the archived run 35.06_wikitext-103_K128_paper-arms
K128_PAPER_ARMS_BASE_RAW: Dict[str, Any] = {
    "vocab_size": 50257,
    "max_seq_len": 256,
    "batch_size": 32,
    "max_steps": 15000,
    "warmup_steps": 250,
    "min_lr_frac": 0.0,
    "grad_accum_steps": 1,
    "grad_clip": 1.0,
    "grad_clip_scope": "group",
    "max_failed_step_skips": None,
    "max_consecutive_skips": None,
    "loss_spike_skip_nats": None,
    "weight_ema_decay": None,
    "weight_ema_start_frac": 0.5,
    "weight_ema_update_interval": 1,
    "weight_ema_device": "same",
    "seed": 6,
    "deterministic": False,
    "log_interval": 500,
    "eval_interval": 3000,
    "checkpoint_interval": 15000,
    "checkpoint_keep_last": 1,
    "checkpoint_at_end": True,
    "block_variance_at_log": True,
    "val_diagnostic_batches": 1,
    "diagnose_canonical_free_energy": False,
    "diagnose_agent_elbo": False,
    "eval_stride": 64,
    "generate_embedding_figures": False,
    "resume_from": None,
    "trust_resume_checkpoint": False,
    "embed_dim": 128,
    "n_heads": 4,
    "n_layers": 6,
    "n_e_steps": 1,
    "family": "gaussian_diagonal",
    "prior_covariance_table": "diagonal",
    "mu_init_std": 0.065,
    "sigma_init": 15,
    "phi_scale": 0.001,
    "pos_phi_scale": 0.02,
    "encode_mode": "per_token",
    "decode_mode": "diagonal_chunked",
    "decode_coordinates": "local",
    "decode_unigram_prior": True,
    "decode_second_order": False,
    "untie_decode_bank": True,
    "decode_tau": 0.1,
    "unigram_kappa": 1,
    "decode_covariance": "belief",
    "decode_chunk_size": 8192,
    "decode_ce_checkpoint": "auto",
    "decode_logits_amp": True,
    "decode_av_precision": "fp32",
    "decode_ranking_fp64_escalation": False,
    "decode_ce_triton": True,
    "gauge_group": "block_glk",
    "gauge_tying": "per_head",
    "gauge_transport": "on",
    "group_n": None,
    "irrep_spec": None,
    "irrep_max_rank": None,
    "irrep_spec_seed": 0,
    "irrep_min_rank": 1,
    "use_cg_coupling": False,
    "cg_covariance_mode": "passthrough",
    "cg_covariance_floor": 1e-06,
    "cg_energy_weight": 0.0,
    "pos_phi": "none",
    "rope_mode": "none",
    "pos_phi_project_slk": False,
    "rope_base": 100,
    "rope_fraction": 1,
    "attention_mode": "projected_predictive",
    "kappa_beta": 1,
    "learn_attention_temperature": False,
    "beta_attention_prior": "causal_alibi",
    "alibi_slope": 1.0,
    "attention_window": 128,
    "relational_routing": "gaussian_kl",
    "tie_comparison_maps": False,
    "relational_key_noise": 1,
    "predictive_readout": "kernel",
    "minimal_agent_inference": "mean_field",
    "minimal_agent_cavi_steps": 1,
    "predictive_covariance": "passthrough",
    "predictive_covariance_floor": 0.0001,
    "predictive_covariance_floor_mode": "max",
    "predictive_covariance_ceiling": None,
    "minimal_agent_channel_noise": 1.0,
    "predictive_covariance_checkpoint": False,
    "predictive_covariance_fp64_escalation": False,
    "predictive_covariance_precision": "fp32",
    "predictive_covariance_spread_squares": False,
    "predictive_covariance_symmetric_pairs": False,
    "attention_residual": True,
    "content_link_chart": "exponential",
    "content_link_edges": "off",
    "content_link_edge_rank": 4,
    "content_link_latent": False,
    "content_link_latent_steps": 1,
    "content_link_latent_sigma": 0.1,
    "content_link_latent_damping": 1.0,
    "content_link_loop_weight": 0.0,
    "content_link_loop_window": 1,
    "relational_receiver_measurement": "inverse",
    "relational_receiver_update": "closed_form",
    "relational_receiver_damping": 1.0,
    "relational_receiver_noise": 1.0,
    "lambda_alpha_mode": "state_dependent",
    "b0": 1.0,
    "c0": 1.0,
    "lambda_beta": 1.0,
    "mstep_self_coupling_weight": 0.0,
    "self_kl_max": None,
    "norm_type_block": "layernorm",
    "layernorm_affine": True,
    "block_norm_covariance": "passthrough",
    "block_norm_trace_cap": True,
    "block_norm_cap_moment_fallback": False,
    "block_coordinates": "local",
    "prior_handoff_rho": 1.0,
    "prior_handoff_sigma": 0.0,
    "use_block_mlp": True,
    "block_mlp_tie_layers": False,
    "block_mlp_mode": "coordinate",
    "block_mlp_covariance": "passthrough",
    "block_mlp_activation": "gelu",
    "block_mlp_inference": "mean_field",
    "block_mlp_cavi_steps": 1,
    "block_mlp_em_weight": 0.0,
    "per_type_hidden_bias": False,
    "block_mlp_expansion": 8,
    "block_mlp_dropout": 0.0,
    "block_mlp_covariance_floor": 0.0001,
    "block_mlp_template_init_variance": 10.0,
    "block_mlp_template_init": "working_variance",
    "block_mlp_template_init_pull": 0.09,
    "block_memory_regression_rank": 2,
    "block_memory_result_noise_ratio": 0.01,
    "block_memory_regime_transition": "off",
    "block_memory_regime_beta": 1.0,
    "block_memory_regime_stay": 0.9,
    "block_memory_tile_mib": 1024,
    "block_memory_triton": True,
    "e_q_mu_lr": 0.2,
    "e_q_sigma_lr": 0.01,
    "e_mu_q_trust": 2,
    "e_sigma_q_trust": 1.0,
    "skip_belief_sigma_update": False,
    "m_phi_update_mode": "adamw",
    "m_phi_group_retraction": "chart",
    "m_phi_group_log_fallback": "series",
    "m_phi_group_differential_mode": "series",
    "phi_mstep_max_matrix_norm": None,
    "phi_frame_condition_max": 20,
    "phi_type_dropout": 0.0,
    "phi_type_dropout_freq_scale": 1e-05,
    "m_phi_sparse_rows": False,
    "m_phi_group_trust_radius": 0.1,
    "m_phi_fisher_rotation_weight": 2.0,
    "m_phi_fisher_completion": "rotation",
    "m_table_update_mode": "fisher",
    "m_table_fisher_lr": 0.125,
    "m_table_fisher_trust_radius": 0.5,
    "m_decode_update_mode": "adamw",
    "m_p_mu_lr": 0.02,
    "m_p_sigma_lr": 0.001,
    "m_phi_lr": 0.002,
    "m_pos_phi_lr": 0.003,
    "m_decode_mu_lr": 0.005,
    "m_decode_sigma_lr": 0.001,
    "m_relational_score_lr": 0.0075,
    "m_relational_content_lr": 0.001,
    "m_block_mlp_lr": 0.0025,
    "m_layernorm_lr": 0.003,
    "m_per_type_hidden_bias_lr": 0.0025,
    "weight_decay": 0.06,
    "mu_weight_decay": 0,
    "decode_mu_weight_decay": 0,
    "sigma_weight_decay": 0,
    "phi_weight_decay": 0.2,
    "relational_score_weight_decay": 0.0,
    "eps": 1e-06,
    "kl_max": 128,
    "routing_kl_max_reference": "query_shifted",
    "pair_kl_gemm_tol": None,
    "relational_tile_mib": 512,
    "relational_diag_moments_kernel": "triton",
    "sigma_max": 100.0,
    "transport_chart_max_norm": 50.0,
    "amp_dtype": None,
    "fp32_matmul_precision": "high",
    "frame_pair_escalation_tol": None,
    "projected_factorization": "gram",
}

# Verbatim from config.json of the archived run 25.12_wikitext-103_K192_block_glk_mlp_s6
K192_2512_BASE_RAW: Dict[str, Any] = {
    "vocab_size": 50257,
    "max_seq_len": 256,
    "batch_size": 32,
    "max_steps": 120000,
    "warmup_steps": 250,
    "min_lr_frac": 0.0,
    "grad_accum_steps": 1,
    "grad_clip": 1.0,
    "grad_clip_scope": "group",
    "max_failed_step_skips": None,
    "max_consecutive_skips": None,
    "loss_spike_skip_nats": None,
    "weight_ema_decay": None,
    "weight_ema_start_frac": 0.5,
    "weight_ema_update_interval": 1,
    "weight_ema_device": "same",
    "seed": 6,
    "deterministic": False,
    "log_interval": 2500,
    "eval_interval": 15000,
    "checkpoint_interval": 60000,
    "checkpoint_keep_last": 1,
    "checkpoint_at_end": True,
    "block_variance_at_log": True,
    "val_diagnostic_batches": 1,
    "diagnose_canonical_free_energy": False,
    "diagnose_agent_elbo": False,
    "eval_stride": 64,
    "generate_embedding_figures": False,
    "resume_from": None,
    "trust_resume_checkpoint": False,
    "embed_dim": 192,
    "n_heads": 6,
    "n_layers": 8,
    "n_e_steps": 1,
    "family": "gaussian_diagonal",
    "prior_covariance_table": "diagonal",
    "mu_init_std": 0.065,
    "sigma_init": 15,
    "phi_scale": 0.001,
    "pos_phi_scale": 0.02,
    "encode_mode": "per_token",
    "decode_mode": "diagonal_chunked",
    "decode_coordinates": "local",
    "decode_unigram_prior": True,
    "decode_second_order": False,
    "untie_decode_bank": True,
    "decode_tau": 0.1,
    "unigram_kappa": 1,
    "decode_covariance": "belief",
    "decode_chunk_size": 8192,
    "decode_ce_checkpoint": "auto",
    "decode_logits_amp": True,
    "decode_av_precision": "fp32",
    "decode_ranking_fp64_escalation": False,
    "decode_ce_triton": True,
    "gauge_group": "block_glk",
    "gauge_tying": "per_head",
    "gauge_transport": "on",
    "group_n": None,
    "irrep_spec": None,
    "irrep_max_rank": None,
    "irrep_spec_seed": 0,
    "irrep_min_rank": 1,
    "use_cg_coupling": False,
    "cg_covariance_mode": "passthrough",
    "cg_covariance_floor": 1e-06,
    "cg_energy_weight": 0.0,
    "pos_phi": "none",
    "rope_mode": "comparison_invariant",
    "pos_phi_project_slk": False,
    "rope_base": 100,
    "rope_fraction": 1,
    "attention_mode": "projected_predictive",
    "kappa_beta": 1,
    "learn_attention_temperature": False,
    "beta_attention_prior": "causal_alibi",
    "alibi_slope": 1.0,
    "attention_window": 128,
    "relational_routing": "gaussian_kl",
    "tie_comparison_maps": False,
    "relational_key_noise": 1,
    "predictive_readout": "kernel",
    "minimal_agent_inference": "mean_field",
    "minimal_agent_cavi_steps": 1,
    "predictive_covariance": "passthrough",
    "predictive_covariance_floor": 0.0001,
    "predictive_covariance_floor_mode": "max",
    "predictive_covariance_ceiling": None,
    "minimal_agent_channel_noise": 1.0,
    "predictive_covariance_checkpoint": False,
    "predictive_covariance_fp64_escalation": False,
    "predictive_covariance_precision": "fp32",
    "predictive_covariance_spread_squares": False,
    "predictive_covariance_symmetric_pairs": False,
    "attention_residual": True,
    "content_link_chart": "exponential",
    "content_link_edges": "off",
    "content_link_edge_rank": 4,
    "content_link_latent": False,
    "content_link_latent_steps": 1,
    "content_link_latent_sigma": 0.1,
    "content_link_latent_damping": 1.0,
    "content_link_loop_weight": 0.0,
    "content_link_loop_window": 1,
    "relational_receiver_measurement": "inverse",
    "relational_receiver_update": "closed_form",
    "relational_receiver_damping": 1.0,
    "relational_receiver_noise": 1.0,
    "lambda_alpha_mode": "state_dependent",
    "b0": 1.0,
    "c0": 1.0,
    "lambda_beta": 1.0,
    "mstep_self_coupling_weight": 0.0,
    "self_kl_max": None,
    "norm_type_block": "layernorm",
    "layernorm_affine": True,
    "block_norm_covariance": "passthrough",
    "block_norm_trace_cap": True,
    "block_norm_cap_moment_fallback": False,
    "block_coordinates": "local",
    "prior_handoff_rho": 1.0,
    "prior_handoff_sigma": 0.0,
    "use_block_mlp": True,
    "block_mlp_mode": "coordinate",
    "block_mlp_covariance": "passthrough",
    "block_mlp_activation": "gelu",
    "block_mlp_inference": "mean_field",
    "block_mlp_cavi_steps": 1,
    "block_mlp_em_weight": 0.0,
    "per_type_hidden_bias": False,
    "block_mlp_expansion": 8,
    "block_mlp_dropout": 0.0,
    "block_mlp_covariance_floor": 0.0001,
    "block_mlp_template_init_variance": 10.0,
    "block_mlp_template_init": "working_variance",
    "block_mlp_template_init_pull": 0.09,
    "block_memory_regression_rank": None,
    "block_memory_result_noise_ratio": 0.01,
    "e_q_mu_lr": 0.2,
    "e_q_sigma_lr": 0.01,
    "e_mu_q_trust": 2,
    "e_sigma_q_trust": 1.0,
    "skip_belief_sigma_update": False,
    "m_phi_update_mode": "adamw",
    "m_phi_group_retraction": "chart",
    "m_phi_group_log_fallback": "series",
    "m_phi_group_differential_mode": "series",
    "phi_mstep_max_matrix_norm": None,
    "phi_frame_condition_max": 20,
    "m_phi_sparse_rows": False,
    "m_phi_group_trust_radius": 0.1,
    "m_phi_fisher_rotation_weight": 2.0,
    "m_phi_fisher_completion": "rotation",
    "m_table_update_mode": "fisher",
    "m_table_fisher_lr": 0.125,
    "m_table_fisher_trust_radius": 0.5,
    "m_decode_update_mode": "adamw",
    "m_p_mu_lr": 0.02,
    "m_p_sigma_lr": 0.001,
    "m_phi_lr": 0.002,
    "m_pos_phi_lr": 0.003,
    "m_decode_mu_lr": 0.005,
    "m_decode_sigma_lr": 0.001,
    "m_relational_score_lr": 0.0075,
    "m_relational_content_lr": 0.001,
    "m_block_mlp_lr": 0.0025,
    "m_layernorm_lr": 0.003,
    "m_per_type_hidden_bias_lr": 0.0025,
    "weight_decay": 0.06,
    "mu_weight_decay": 0,
    "decode_mu_weight_decay": 0,
    "sigma_weight_decay": 0,
    "phi_weight_decay": 0.2,
    "relational_score_weight_decay": 0.0,
    "eps": 1e-06,
    "kl_max": 128,
    "routing_kl_max_reference": "query_shifted",
    "pair_kl_gemm_tol": None,
    "relational_tile_mib": 512,
    "relational_diag_moments_kernel": "triton",
    "sigma_max": 100.0,
    "transport_chart_max_norm": 50.0,
    "amp_dtype": None,
    "fp32_matmul_precision": "high",
    "frame_pair_escalation_tol": None,
    "projected_factorization": "gram",
}

_CHECKPOINT_RE = re.compile(r"^step_(\d+)\.pt$")
_IN_PROGRESS_PREFIX = "_in_progress_"
_MANIFEST_FILE = "colab_manifest.json"
_SUMMARY_FILE = "colab_summary.md"


# ================================================================================================
# CONFIGURATION RESOLUTION
# ================================================================================================

def _parse_bool_env(raw: str, name: str) -> bool:
    norm = raw.strip().lower()
    if norm in ("1", "true", "yes", "on"):
        return True
    if norm in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"{name}={raw!r} must be a boolean string (1/0/true/false)")


def default_local_work_dir() -> Path:
    r"""Fast local SSD workspace: ``/content/vfe3_work`` on Colab, ``./vfe3_runs/colab_work`` locally."""
    if Path("/content").is_dir():
        return Path("/content/vfe3_work")
    return ROOT / "vfe3_runs" / "colab_work"


def default_drive_sync_dir() -> Optional[Path]:
    r"""Default Google Drive sync target when mounted on Colab, else ``None``."""
    drive_home = Path("/content/drive/MyDrive")
    if drive_home.is_dir():
        return drive_home / "vfe3_colab_runs"
    return None


def effective_config(
    base_config: Optional[Mapping[str, Any]] = None,
    env: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    r"""Merge ``CONFIG`` with optional ``VFE3_COLAB_*`` environment overrides."""
    cfg = copy.deepcopy(dict(CONFIG if base_config is None else base_config))
    source_env = os.environ if env is None else env

    if source_env.get("VFE3_COLAB_SUITE"):
        cfg["suite"] = source_env["VFE3_COLAB_SUITE"].strip()
    if source_env.get("VFE3_COLAB_DRIVE_DIR"):
        raw_drive = source_env["VFE3_COLAB_DRIVE_DIR"].strip()
        cfg["drive_sync_dir"] = None if raw_drive.lower() in ("", "none") else raw_drive
    if source_env.get("VFE3_COLAB_LOCAL_DIR"):
        cfg["local_work_dir"] = source_env["VFE3_COLAB_LOCAL_DIR"].strip()
    if source_env.get("VFE3_COLAB_DRY_RUN"):
        cfg["dry_run"] = _parse_bool_env(source_env["VFE3_COLAB_DRY_RUN"], "VFE3_COLAB_DRY_RUN")
    if source_env.get("VFE3_COLAB_REQUIRE_CLEAN_GIT"):
        cfg["require_clean_git"] = _parse_bool_env(
            source_env["VFE3_COLAB_REQUIRE_CLEAN_GIT"], "VFE3_COLAB_REQUIRE_CLEAN_GIT"
        )
    if "VFE3_COLAB_SECOND_CORPUS" in source_env:
        raw_corpus = source_env["VFE3_COLAB_SECOND_CORPUS"].strip()
        cfg["second_corpus"] = None if raw_corpus.lower() in ("", "none") else raw_corpus
    if source_env.get("VFE3_COLAB_POSTHOC_CHECKPOINTS"):
        raw_ckpts = source_env["VFE3_COLAB_POSTHOC_CHECKPOINTS"].strip()
        cfg["posthoc_checkpoints"] = [p.strip() for p in raw_ckpts.split(",") if p.strip()]

    if cfg["suite"] not in VALID_SUITES:
        raise ValueError(f"Unknown suite {cfg['suite']!r}; expected one of {VALID_SUITES}")
    if cfg["second_corpus"] is not None and cfg["second_corpus"] not in SECOND_CORPORA:
        raise ValueError(
            f"second_corpus must be one of {SECOND_CORPORA} or None, got {cfg['second_corpus']!r}"
        )
    unknown_arms = [a for a in cfg.get("receiver_links_arms") or () if a not in RECEIVER_LINK_ARMS]
    if unknown_arms:
        raise ValueError(f"receiver_links_arms {unknown_arms} are not in {tuple(RECEIVER_LINK_ARMS)}")
    unknown_deconfound = [a for a in cfg.get("deconfound_arms") or () if a not in DECONFOUND_ARMS]
    if unknown_deconfound:
        raise ValueError(f"deconfound_arms {unknown_deconfound} are not in {tuple(DECONFOUND_ARMS)}")
    unknown_pairs = [a for a in cfg.get("covariant_pair_arms") or () if a not in COVARIANT_PAIR_ARMS]
    if unknown_pairs:
        raise ValueError(f"covariant_pair_arms {unknown_pairs} are not in {tuple(COVARIANT_PAIR_ARMS)}")
    if len(cfg["seeds"]) != len(cfg["data_seeds"]):
        raise ValueError(
            f"seeds (len {len(cfg['seeds'])}) and data_seeds (len {len(cfg['data_seeds'])}) must match"
        )
    return cfg


def resolve_paths(cfg: Mapping[str, Any]) -> Tuple[Path, Optional[Path]]:
    r"""Resolve ``(local_work_dir, drive_sync_dir)`` from an effective config mapping."""
    local_raw = cfg.get("local_work_dir")
    local_dir = Path(local_raw) if local_raw else default_local_work_dir()
    if not local_dir.is_absolute():
        local_dir = ROOT / local_dir
    drive_raw = cfg.get("drive_sync_dir")
    drive_dir = Path(drive_raw) if drive_raw else default_drive_sync_dir()
    if drive_dir is not None and not drive_dir.is_absolute():
        drive_dir = ROOT / drive_dir
    return local_dir, drive_dir


def tier1_seed_pairs(cfg: Mapping[str, Any]) -> List[Tuple[int, int]]:
    return [(int(s), int(d)) for s, d in zip(cfg["seeds"], cfg["data_seeds"])]


def tier2_seed_pairs(cfg: Mapping[str, Any]) -> List[Tuple[int, int]]:
    pairs: List[Tuple[int, int]] = []
    for entry in cfg["tier2_seeds"]:
        if isinstance(entry, int):
            pairs.append((int(entry), int(entry)))
        else:
            pairs.append((int(entry[0]), int(entry[1])))
    return pairs


def run_label(arm_slug: str, seed: int, data_seed: int) -> str:
    return f"{arm_slug}_s{int(seed)}_d{int(data_seed)}"


# ================================================================================================
# BASE CONFIG LOADERS & SUITE SPECIFICATION BUILDERS
# ================================================================================================

@dataclass
class RunSpec:
    r"""One arm inside one Colab suite (config, dataset, seeds, and paired-summary metadata)."""

    suite: str
    arm_slug: str
    arm_label: str
    kind: str                                  # "vfe" | "baseline"
    dataset: str
    cfg: Any                                   # VFE3Config or BaselineConfig
    seeds: List[Tuple[int, int]]
    reference_slug: Optional[str] = None       # Sibling arm slug for paired Delta CE +/- SE
    reference_ce: Optional[float] = None       # Scalar reference CE (e.g. ln(25.12) in tier2)
    notes: List[str] = field(default_factory=list)
    params: Optional[Dict[str, int]] = None


def _quiet_build(fn):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn()


def load_k128_base_cfg() -> Any:
    r"""Build the validated ``VFE3Config`` for the ``k128_paper_arms`` (35.06) base protocol."""
    from vfe3.legacy_config import lenient_config_from_serialized

    cfg, _dropped = _quiet_build(
        lambda: lenient_config_from_serialized(dict(K128_PAPER_ARMS_BASE_RAW), source="k128_paper_arms")
    )
    return cfg


def load_k192_base_cfg() -> Any:
    r"""Build the validated ``VFE3Config`` for the ``25.12`` (K=192, 8L, 120k) base run."""
    from vfe3.legacy_config import lenient_config_from_serialized

    cfg, _dropped = _quiet_build(
        lambda: lenient_config_from_serialized(dict(K192_2512_BASE_RAW), source="k192_2512")
    )
    return cfg


def _apply_checkpoint_cadence(cfg: Any, checkpoint_interval: Optional[int]) -> Any:
    r"""Apply periodic resumable checkpoint cadence to a VFE config (no-op when None)."""
    import paper_arms as pa

    if checkpoint_interval is None or int(checkpoint_interval) <= 0:
        return cfg
    interval = min(int(checkpoint_interval), int(cfg.max_steps))
    return pa.resumable_cadence(cfg, interval)


def _type_bias_overrides(base_cfg: Any) -> Dict[str, Any]:
    r"""The per-type MLP hidden bias, a :math:`V \times n_{\mathrm{gen}}` table (the size of a second frame table), at
    the frame table's step size; the base records another ``m_per_type_hidden_bias_lr``."""
    return {"per_type_hidden_bias": True, "m_per_type_hidden_bias_lr": base_cfg.m_phi_lr}


def _compute_spec_params(spec: RunSpec) -> Dict[str, int]:
    import paper_arms as pa

    if spec.kind == "vfe":
        return pa._vfe_counts(spec.cfg)
    return pa._baseline_counts(spec.cfg)


def _build_tier1_nongroup(cfg_map: Mapping[str, Any], *, compute_counts: bool) -> List[RunSpec]:
    import paper_arms as pa

    base_cfg = load_k128_base_cfg()
    seeds = tier1_seed_pairs(cfg_map)
    ckpt_every = cfg_map.get("checkpoint_interval")
    specs: List[RunSpec] = []

    if cfg_map.get("include_evaluated_ref", True):
        eval_cfg = _apply_checkpoint_cadence(base_cfg, ckpt_every)
        spec_eval = RunSpec(
            suite="tier1_nongroup",
            arm_slug="evaluated",
            arm_label="Evaluated: learned GL(K) exp frames (reference)",
            kind="vfe",
            dataset="wikitext-103",
            cfg=eval_cfg,
            seeds=list(seeds),
            notes=["paper_arms k128 base protocol (K=128, 4H, 6L, 15k steps, block_glk group_exp)"],
        )
        if compute_counts:
            spec_eval.params = _compute_spec_params(spec_eval)
        specs.append(spec_eval)

    ref_slug = "evaluated" if cfg_map.get("include_evaluated_ref", True) else None

    # Non-group frame controls (zero matrix_exp, zero linalg.inv, no B = A^{-1} closure).
    # Validated requirements: phi_frame_condition_max=None and phi_mstep_max_matrix_norm=None
    # (Lie-algebra condition/norm projections do not apply to non-group frames).
    nongroup_arms: Sequence[Tuple[str, str, str, str]] = (
        (
            "nongroup_affine_signed",
            "Non-group signed affine frames (I + dA, I - dA; param-matched)",
            "nongroup_affine_signed",
            "frame_parameterization='nongroup_affine_signed' (A_v = I + dA_v, B_v = I - dA_v, "
            "no matrix_exp, BA = I - dA^2 != I; exact 1:1 parameter match with evaluated)",
        ),
        (
            "nongroup_lowrank_pair",
            "Non-group independent low-rank pair (I + L_a R_a^T, I + L_b R_b^T; param-matched)",
            "nongroup_lowrank_pair",
            "frame_parameterization='nongroup_lowrank_pair' (independent A_v = I + L_a R_a^T, "
            "B_v = I + L_b R_b^T at rank d/4, zero shared params, no matrix_exp; exact 1:1 parameter match)",
        ),
        (
            "nongroup_affine_pair",
            "Non-group unconstrained two-matrix frames (A_v, B_v; +V*n_gen params)",
            "nongroup_affine_pair",
            "frame_parameterization='nongroup_affine_pair' (independent A_v = I + dA_v, B_v = I + dB_v, "
            "no matrix_exp; phi_frame_condition_max=None; adds +V*n_gen params via phi_inv_embed)",
        ),
    )
    for arm_slug, arm_label, mode, note in nongroup_arms:
        nongroup_overrides: Dict[str, Any] = {
            "frame_parameterization": mode,
            "phi_frame_condition_max": None,
            "phi_mstep_max_matrix_norm": None,
        }
        nongroup_cfg = pa.rebuild(base_cfg, nongroup_overrides, f"tier1_nongroup: {arm_slug}")
        nongroup_cfg = _apply_checkpoint_cadence(nongroup_cfg, ckpt_every)
        spec_ng = RunSpec(
            suite="tier1_nongroup",
            arm_slug=arm_slug,
            arm_label=arm_label,
            kind="vfe",
            dataset="wikitext-103",
            cfg=nongroup_cfg,
            seeds=list(seeds),
            reference_slug=ref_slug,
            notes=[note],
        )
        if compute_counts:
            spec_ng.params = _compute_spec_params(spec_ng)
        specs.append(spec_ng)

    # The size control of nongroup_affine_pair: the second per-type table is spent on an MLP hidden bias instead of
    # a second frame map. The frame-step settings are those of the pair arm (no condition bound).
    control_cfg = pa.rebuild(base_cfg, {
        **_type_bias_overrides(base_cfg), "phi_frame_condition_max": None, "phi_mstep_max_matrix_norm": None,
    }, "tier1_nongroup: group_type_bias")
    spec_control = RunSpec(
        suite="tier1_nongroup",
        arm_slug="group_type_bias",
        arm_label="Group frames plus per-type MLP hidden bias (size control for the two-matrix arm)",
        kind="vfe",
        dataset="wikitext-103",
        cfg=_apply_checkpoint_cadence(control_cfg, ckpt_every),
        seeds=list(seeds),
        reference_slug=ref_slug,
        notes=["group_exp frames with per_type_hidden_bias (V x n_gen, the size of phi_inv_embed) at the frame table's "
               "step size; phi_frame_condition_max=None as in nongroup_affine_pair; same parameter count"],
    )
    if compute_counts:
        spec_control.params = _compute_spec_params(spec_control)
    specs.append(spec_control)
    return specs


def _build_tier1_covariant_rest(cfg_map: Mapping[str, Any], *, compute_counts: bool) -> List[RunSpec]:
    r"""Build the 3-seed REST-tier covariant arms directly through ``paper_arms.resolve_arm``."""
    import paper_arms as pa

    base_cfg = load_k128_base_cfg()
    base = pa.Base(name="k128_paper_arms", run_dir=ROOT, cfg=base_cfg, dataset="wikitext-103")
    seeds = tier1_seed_pairs(cfg_map)
    ckpt_every = cfg_map.get("checkpoint_interval")
    baseline_overrides = dict(cfg_map.get("baseline_overrides") or {"lr": 3e-3})

    # Exact REST-tier covariant stack + frame-free twin + reference/intertwiner controls in paper_arms.ARMS.
    rest_arms: Sequence[Tuple[str, Optional[str]]] = (
        ("Head-block family, normalization, MLP and decoder in reference coordinates", None),
        ("Head-block family, frame-free Cholesky table", "block_family_reference"),
        ("LayerNorm and MLP in reference coordinates", "block_family_reference"),
        ("Intertwiner-constrained nonlinear block", "block_family_reference"),
    )

    specs: List[RunSpec] = []
    for label, ref_slug in rest_arms:
        plan = pa.resolve_arm(
            base,
            label,
            pa.ARMS[label],
            budget="base_protocol",
            seeds=seeds,
            counts=compute_counts,
            baseline_overrides=baseline_overrides,
        )
        if plan.status != "ready":
            raise RuntimeError(
                f"tier1_covariant_rest arm {label!r} did not resolve as ready "
                f"(status={plan.status!r}, reason={plan.reason!r})"
            )
        arm_cfg = _apply_checkpoint_cadence(plan.cfg, ckpt_every) if plan.kind == "vfe" else plan.cfg
        specs.append(
            RunSpec(
                suite="tier1_covariant_rest",
                arm_slug=plan.slug,
                arm_label=label,
                kind=plan.kind,
                dataset=str(plan.dataset),
                cfg=arm_cfg,
                seeds=list(seeds),
                reference_slug=ref_slug,
                notes=list(plan.notes),
                params=plan.params,
            )
        )
    return specs


def _build_tier1_receiver_links(cfg_map: Mapping[str, Any], *, compute_counts: bool) -> List[RunSpec]:
    r"""Build the 3-seed H5 and H8 arms on the k128 base, the overrides of each from :data:`RECEIVER_LINK_ARMS`."""
    import paper_arms as pa

    base_cfg = load_k128_base_cfg()
    seeds = tier1_seed_pairs(cfg_map)
    ckpt_every = cfg_map.get("checkpoint_interval")
    arms = tuple(cfg_map.get("receiver_links_arms") or ())
    if not arms:
        raise ValueError("tier1_receiver_links: receiver_links_arms is empty")
    specs: List[RunSpec] = []
    ref_slug: Optional[str] = None
    if cfg_map.get("include_evaluated_ref", True):
        spec_eval = RunSpec(
            suite="tier1_receiver_links",
            arm_slug="evaluated",
            arm_label="Evaluated: kernel readout, shared exponential link (reference)",
            kind="vfe",
            dataset="wikitext-103",
            cfg=_apply_checkpoint_cadence(base_cfg, ckpt_every),
            seeds=list(seeds),
            notes=["paper_arms k128 base protocol (K=128, 4H, 6L, 15k steps, block_glk group_exp)"],
        )
        if compute_counts:
            spec_eval.params = _compute_spec_params(spec_eval)
        specs.append(spec_eval)
        ref_slug = "evaluated"
    for slug in arms:
        label, overrides, note = RECEIVER_LINK_ARMS[slug]
        arm_cfg = pa.rebuild(base_cfg, overrides, f"tier1_receiver_links: {slug}")
        spec = RunSpec(
            suite="tier1_receiver_links",
            arm_slug=slug,
            arm_label=label,
            kind="vfe",
            dataset="wikitext-103",
            cfg=_apply_checkpoint_cadence(arm_cfg, ckpt_every),
            seeds=list(seeds),
            reference_slug=ref_slug,
            notes=[note],
        )
        if compute_counts:
            spec.params = _compute_spec_params(spec)
        specs.append(spec)
    return specs


def _build_tier1_deconfound(cfg_map: Mapping[str, Any], *, compute_counts: bool) -> List[RunSpec]:
    r"""Build the 3-seed H3 and H4 de-confounding arms (:data:`DECONFOUND_ARMS`) on the k128 base.

    Every arm differs from the base in its declared overrides alone, and an override the base already has is
    refused, so no arm silently equals ``evaluated``. ``deconfound_h3_decode_covariance``, when set, is added to
    both H3 arms, which keeps them paired.
    """
    import paper_arms as pa

    base_cfg = load_k128_base_cfg()
    seeds = tier1_seed_pairs(cfg_map)
    ckpt_every = cfg_map.get("checkpoint_interval")
    arms = tuple(cfg_map.get("deconfound_arms") or DECONFOUND_ARMS)
    unknown = [a for a in arms if a not in DECONFOUND_ARMS]
    if unknown:
        raise ValueError(f"deconfound_arms {unknown} are not in {tuple(DECONFOUND_ARMS)}")
    decode_covariance = cfg_map.get("deconfound_h3_decode_covariance")
    specs: List[RunSpec] = []
    for slug in arms:
        label, declared, ref_slug, note = DECONFOUND_ARMS[slug]
        overrides = dict(declared)
        notes = [note]
        if decode_covariance is not None and slug in _H3_DECONFOUND_ARMS:
            overrides["decode_covariance"] = str(decode_covariance)
            notes.append(f"decode_covariance={decode_covariance!r} in both H3 arms")
        already = sorted(k for k, v in overrides.items() if getattr(base_cfg, k) == v)
        if already:
            raise ValueError(f"tier1_deconfound arm {slug!r}: the k128 base already has {already}")
        arm_cfg = pa.rebuild(base_cfg, overrides, f"tier1_deconfound: {slug}")
        spec = RunSpec(
            suite="tier1_deconfound",
            arm_slug=slug,
            arm_label=label,
            kind="vfe",
            dataset="wikitext-103",
            cfg=_apply_checkpoint_cadence(arm_cfg, ckpt_every),
            seeds=list(seeds),
            reference_slug=ref_slug if ref_slug in arms else None,
            notes=notes,
        )
        if compute_counts:
            spec.params = _compute_spec_params(spec)
        specs.append(spec)
    return specs


def _build_tier1_corpora(cfg_map: Mapping[str, Any], *, compute_counts: bool) -> List[RunSpec]:
    r"""Build the clean-git 3-seed core 4-arm suite on ``wikitext-103-word-eos`` and ``second_corpus``."""
    import paper_arms as pa
    from vfe3.data.datasets import is_word_level, tokenizer_vocab_size

    base_cfg = load_k128_base_cfg()
    seeds = tier1_seed_pairs(cfg_map)
    ckpt_every = cfg_map.get("checkpoint_interval")
    baseline_overrides = dict(cfg_map.get("baseline_overrides") or {"lr": 3e-3})
    budget = str(cfg_map.get("corpora_budget", "base_protocol"))
    if budget not in pa.BUDGETS:
        raise ValueError(f"corpora_budget must be one of {tuple(pa.BUDGETS)}, got {budget!r}")

    corpora: List[str] = ["wikitext-103-word-eos"]
    second = cfg_map.get("second_corpus")
    if second is not None:
        corpora.append(str(second))

    core_labels: Sequence[Tuple[str, str]] = (
        (pa.EVALUATED, "evaluated"),
        ("Covariance-blind routing (mean distance)", "mean_distance"),
        ("Matched total parameters", "tf_matched_total"),
        ("Per-type read table, ALiBi, realization optimizer", "tf_type_table_alibi_opt"),
    )

    specs: List[RunSpec] = []
    for corpus in corpora:
        vocab_size = int(tokenizer_vocab_size(corpus))
        corpus_overrides: Dict[str, Any] = {"vocab_size": vocab_size}
        if is_word_level(corpus):
            corpus_overrides["decode_ce_checkpoint"] = "auto_aggregate"
        corpus_base_cfg = pa.rebuild(base_cfg, corpus_overrides, f"tier1_corpora base ({corpus})")
        corpus_base = pa.Base(name=f"k128_{corpus}", run_dir=ROOT, cfg=corpus_base_cfg, dataset=corpus)
        corpus_tag = corpus.replace("-", "_")
        ref_slug = f"{corpus_tag}__evaluated"

        for label, short_slug in core_labels:
            plan = pa.resolve_arm(
                corpus_base,
                label,
                pa.ARMS[label],
                budget=budget,
                seeds=seeds,
                counts=compute_counts,
                baseline_overrides=baseline_overrides,
            )
            if plan.status != "ready":
                raise RuntimeError(
                    f"tier1_corpora arm {label!r} on {corpus!r} did not resolve as ready "
                    f"(status={plan.status!r}, reason={plan.reason!r})"
                )
            arm_cfg = _apply_checkpoint_cadence(plan.cfg, ckpt_every) if plan.kind == "vfe" else plan.cfg
            full_slug = f"{corpus_tag}__{short_slug}"
            specs.append(
                RunSpec(
                    suite="tier1_corpora",
                    arm_slug=full_slug,
                    arm_label=f"{corpus}: {label if label != pa.EVALUATED else pa.evaluated_label(corpus_base_cfg)}",
                    kind=plan.kind,
                    dataset=corpus,
                    cfg=arm_cfg,
                    seeds=list(seeds),
                    reference_slug=None if short_slug == "evaluated" else ref_slug,
                    notes=list(plan.notes),
                    params=plan.params,
                )
            )
    return specs


def _build_tier2_2512_controls(cfg_map: Mapping[str, Any], *, compute_counts: bool) -> List[RunSpec]:
    r"""Build matched single-change controls on the ``25.12`` (K=192, 8L, 120k) configuration."""
    import paper_arms as pa

    base_cfg = load_k192_base_cfg()
    seeds = tier2_seed_pairs(cfg_map)
    ckpt_every = cfg_map.get("checkpoint_interval")

    # Note: VFE3Config validates decode_covariance in ("belief", "encoded", "constant"), where
    # "constant" is the isotropic sigma_init * I decode-covariance control.
    controls: Sequence[Tuple[str, str, Dict[str, Any], str]] = (
        (
            "2512_decode_constant",
            "25.12 control: constant isotropic decode covariance (decode_covariance='constant')",
            {"decode_covariance": "constant"},
            "VFE3Config uses decode_covariance='constant' for isotropic sigma_init*I decode covariance",
        ),
        (
            "2512_chart_affine",
            "25.12 control: affine content link chart (content_link_chart='affine')",
            {"content_link_chart": "affine"},
            "Single-change content_link_chart: 'exponential' -> 'affine'",
        ),
        (
            "2512_no_residual",
            "25.12 control: attention residual removed (attention_residual=False)",
            {"attention_residual": False},
            "Single-change attention_residual: True -> False",
        ),
    )

    specs: List[RunSpec] = []
    for slug, label, overrides, note in controls:
        arm_cfg = pa.rebuild(base_cfg, overrides, f"tier2_2512_controls: {slug}")
        arm_cfg = _apply_checkpoint_cadence(arm_cfg, ckpt_every)
        spec = RunSpec(
            suite="tier2_2512_controls",
            arm_slug=slug,
            arm_label=label,
            kind="vfe",
            dataset="wikitext-103",
            cfg=arm_cfg,
            seeds=list(seeds),
            reference_ce=REF_2512_TEST_CE,
            notes=[note, f"Reference baseline: 25.12 test PPL (CE={REF_2512_TEST_CE:.4f})"],
        )
        if compute_counts:
            spec.params = _compute_spec_params(spec)
        specs.append(spec)
    return specs


def _build_tier1_covariant_pairs(cfg_map: Mapping[str, Any], *, compute_counts: bool) -> List[RunSpec]:
    r"""Build the 3-seed frame-pair arms (:data:`COVARIANT_PAIR_ARMS`) on the strictly covariant stack of the k128 base."""
    import paper_arms as pa

    base_cfg = load_k128_base_cfg()
    seeds = tier1_seed_pairs(cfg_map)
    ckpt_every = cfg_map.get("checkpoint_interval")
    arms = tuple(cfg_map.get("covariant_pair_arms") or COVARIANT_PAIR_ARMS)
    specs: List[RunSpec] = []
    for slug in arms:
        label, declared, ref_slug, note = COVARIANT_PAIR_ARMS[slug]
        overrides = {**COVARIANT_STACK, **declared}
        if declared.get("per_type_hidden_bias"):
            overrides.update(_type_bias_overrides(base_cfg))
        arm_cfg = pa.rebuild(base_cfg, overrides, f"tier1_covariant_pairs: {slug}")
        spec = RunSpec(
            suite="tier1_covariant_pairs",
            arm_slug=slug,
            arm_label=label,
            kind="vfe",
            dataset="wikitext-103",
            cfg=_apply_checkpoint_cadence(arm_cfg, ckpt_every),
            seeds=list(seeds),
            reference_slug=ref_slug if ref_slug in arms else None,
            notes=[note],
        )
        if compute_counts:
            spec.params = _compute_spec_params(spec)
        specs.append(spec)
    return specs


def _build_tier1_two_sided_table(cfg_map: Mapping[str, Any], *, compute_counts: bool) -> List[RunSpec]:
    r"""The read-and-write per-type table transformer at the tuned read-only arm's optimizer, 3 seeds, k128 base.

    Both halves come from ``paper_arms.ARMS``, so the arm is one change from each of those rows. It is kept out
    of that table, whose rows are the manuscript's.
    """
    import paper_arms as pa

    two_sided = pa.ARMS["Per-type read-and-write table, ALiBi"]
    tuned_read = pa.ARMS["Per-type read table, ALiBi, realization optimizer"]
    label = "Per-type read-and-write table, ALiBi, realization optimizer"
    spec = {"group": two_sided["group"], "slug": "tf_type_table_rw_alibi_opt",
            "baseline": {**two_sided["baseline"], "overrides": dict(tuned_read["baseline"]["overrides"])}}
    base = pa.Base(name="k128_paper_arms", run_dir=ROOT, cfg=load_k128_base_cfg(), dataset="wikitext-103")
    seeds = tier1_seed_pairs(cfg_map)
    plan = pa.resolve_arm(base, label, spec, budget="base_protocol", seeds=seeds, counts=compute_counts,
                          baseline_overrides=dict(cfg_map.get("baseline_overrides") or {"lr": 3e-3}))
    if plan.status != "ready":
        raise RuntimeError(f"tier1_two_sided_table did not resolve as ready (status={plan.status!r}, "
                           f"reason={plan.reason!r})")
    return [RunSpec(suite="tier1_two_sided_table", arm_slug=spec["slug"], arm_label=label, kind=plan.kind,
                    dataset="wikitext-103", cfg=plan.cfg, seeds=list(seeds), notes=list(plan.notes),
                    params=plan.params)]


def _build_tier1_linear_decoder(cfg_map: Mapping[str, Any], *, compute_counts: bool) -> List[RunSpec]:
    r"""The ``paper_arms`` row "Linear decoder" on the k128 base, 3 seeds."""
    import paper_arms as pa

    label = "Linear decoder"
    base = pa.Base(name="k128_paper_arms", run_dir=ROOT, cfg=load_k128_base_cfg(), dataset="wikitext-103")
    seeds = tier1_seed_pairs(cfg_map)
    plan = pa.resolve_arm(base, label, pa.ARMS[label], budget="base_protocol", seeds=seeds, counts=compute_counts)
    if plan.status != "ready":
        raise RuntimeError(f"tier1_linear_decoder did not resolve as ready (status={plan.status!r}, "
                           f"reason={plan.reason!r})")
    cfg = _apply_checkpoint_cadence(plan.cfg, cfg_map.get("checkpoint_interval"))
    return [RunSpec(suite="tier1_linear_decoder", arm_slug=pa.ARMS[label]["slug"], arm_label=label, kind=plan.kind,
                    dataset="wikitext-103", cfg=cfg, seeds=list(seeds), notes=list(plan.notes), params=plan.params)]


def build_suite_specs(
    suite_name: str,
    cfg_map: Optional[Mapping[str, Any]] = None,
    *,
    compute_counts: bool = False,
) -> List[RunSpec]:
    r"""Build and validate every ``RunSpec`` for ``suite_name``."""
    cfg = effective_config(cfg_map)
    if suite_name == "tier1_nongroup":
        return _build_tier1_nongroup(cfg, compute_counts=compute_counts)
    if suite_name == "tier1_covariant_rest":
        return _build_tier1_covariant_rest(cfg, compute_counts=compute_counts)
    if suite_name == "tier1_corpora":
        return _build_tier1_corpora(cfg, compute_counts=compute_counts)
    if suite_name == "tier1_receiver_links":
        return _build_tier1_receiver_links(cfg, compute_counts=compute_counts)
    if suite_name == "tier1_deconfound":
        return _build_tier1_deconfound(cfg, compute_counts=compute_counts)
    if suite_name == "tier1_covariant_pairs":
        return _build_tier1_covariant_pairs(cfg, compute_counts=compute_counts)
    if suite_name == "tier1_two_sided_table":
        return _build_tier1_two_sided_table(cfg, compute_counts=compute_counts)
    if suite_name == "tier1_linear_decoder":
        return _build_tier1_linear_decoder(cfg, compute_counts=compute_counts)
    if suite_name == "tier2_2512_controls":
        return _build_tier2_2512_controls(cfg, compute_counts=compute_counts)
    if suite_name == "all":
        all_specs: List[RunSpec] = []
        for sub in TRAINING_SUITES:
            all_specs.extend(build_suite_specs(sub, cfg, compute_counts=compute_counts))
        return all_specs
    if suite_name in POSTHOC_SUITES:
        return []
    raise ValueError(f"Unknown suite {suite_name!r}; expected one of {VALID_SUITES}")


# ================================================================================================
# GIT CLEANLINESS GUARD
# ================================================================================================

def git_working_tree_status(repo_root: Path = ROOT) -> Tuple[Optional[str], bool, str]:
    r"""Return ``(head_sha, is_dirty, porcelain_summary)`` for ``repo_root``."""
    git = shutil.which("git")
    if git is None:
        return None, False, ""
    try:
        sha = subprocess.check_output(
            [git, "rev-parse", "HEAD"], cwd=str(repo_root), stderr=subprocess.DEVNULL, text=True, timeout=10
        ).strip()
        porcelain = subprocess.check_output(
            [git, "status", "--porcelain"], cwd=str(repo_root), stderr=subprocess.DEVNULL, text=True, timeout=10
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None, False, ""
    return sha, bool(porcelain), porcelain


def require_clean_git_tree(repo_root: Path = ROOT) -> str:
    r"""Raise ``RuntimeError`` if ``repo_root`` has uncommitted changes; return HEAD SHA when clean."""
    sha, is_dirty, porcelain = git_working_tree_status(repo_root)
    if is_dirty:
        preview = "\n  ".join(porcelain.splitlines()[:20])
        raise RuntimeError(
            "Refusing to launch clean-git JMLR runs because the working tree has uncommitted changes:\n"
            f"  {preview}\n"
            "Commit or stash your changes first, or set CONFIG['require_clean_git'] = False "
            "(or VFE3_COLAB_REQUIRE_CLEAN_GIT=0) for scratch testing."
        )
    return sha or "unknown"


# ================================================================================================
# DISCONNECT-RESILIENT COMPLETION, RESUME & GOOGLE DRIVE SYNC HELPERS
# ================================================================================================

def _finite_float(value: Any) -> Optional[float]:
    if isinstance(value, bool) or value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def is_run_completed(run_dir: Path) -> bool:
    r"""True iff ``run_dir`` holds valid ``summary.json`` (finite test CE) AND ``test_results.json``."""
    summary_path = Path(run_dir) / "summary.json"
    test_results_path = Path(run_dir) / "test_results.json"
    if not (summary_path.is_file() and test_results_path.is_file()):
        return False
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        test_results = json.loads(test_results_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(summary, dict) or not isinstance(test_results, dict):
        return False
    best_ce = _finite_float(summary.get("test_best_ce"))
    final_ce = _finite_float(summary.get("test_ce"))
    return best_ce is not None or final_ce is not None


def _matches_label_dir(name: str, label: str) -> bool:
    r"""Match ``<prefix>_<label>`` (and optional ``_2`` collision suffix), excluding staging dirs."""
    if name.startswith("."):
        return False
    if name == f"{_IN_PROGRESS_PREFIX}{label}":
        return True
    pattern = re.compile(rf"^.+_{re.escape(label)}(?:_\d+)?$")
    return pattern.match(name) is not None


def _arm_dir_for(root: Path, suite: str, arm_slug: str) -> Path:
    return Path(root) / suite / arm_slug


def find_completed_run(
    search_roots: Sequence[Path],
    suite: str,
    arm_slug: str,
    seed: int,
    data_seed: int,
) -> Optional[Path]:
    r"""Return the first completed run directory for ``(suite, arm_slug, seed, data_seed)``."""
    label = run_label(arm_slug, seed, data_seed)
    for root in search_roots:
        arm_dir = _arm_dir_for(root, suite, arm_slug)
        if not arm_dir.is_dir():
            continue
        for child in sorted(arm_dir.iterdir()):
            if not child.is_dir():
                continue
            if child.name.startswith(_IN_PROGRESS_PREFIX) or child.name.startswith("."):
                continue
            if _matches_label_dir(child.name, label) and is_run_completed(child):
                return child
    return None


def find_resumable_checkpoint(
    search_roots: Sequence[Path],
    suite: str,
    arm_slug: str,
    seed: int,
    data_seed: int,
    *,
    max_steps: int,
) -> Optional[Tuple[int, Path, Path]]:
    r"""Find the highest-step resumable ``checkpoints/step_<N>.pt`` across ``search_roots``.

    Returns ``(step, checkpoint_path, source_run_dir)`` or ``None``. Ignores completed runs
    and runs carrying ``failure.json``.
    """
    label = run_label(arm_slug, seed, data_seed)
    best: Optional[Tuple[int, Path, Path]] = None
    for root in search_roots:
        arm_dir = _arm_dir_for(root, suite, arm_slug)
        if not arm_dir.is_dir():
            continue
        for child in sorted(arm_dir.iterdir()):
            if not child.is_dir() or child.name.startswith("."):
                continue
            if not _matches_label_dir(child.name, label):
                continue
            if is_run_completed(child) or (child / "failure.json").is_file():
                continue
            ckpt_dir = child / "checkpoints"
            if not ckpt_dir.is_dir():
                continue
            for ckpt in ckpt_dir.iterdir():
                match = _CHECKPOINT_RE.match(ckpt.name)
                if match is None or not ckpt.is_file():
                    continue
                step = int(match.group(1))
                if 0 < step <= int(max_steps):
                    if best is None or step > best[0]:
                        best = (step, ckpt, child)
    return best


def sync_file_to_drive(src: Path, dst: Path) -> Path:
    r"""Copy ``src`` to ``dst`` safely across local SSD / Google Drive FUSE boundaries."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".sync_{dst.name}_{os.getpid()}.tmp")
    try:
        shutil.copy2(src, tmp)
        try:
            os.replace(tmp, dst)
        except OSError:
            # Drive FUSE occasionally rejects rename-over-existing; unlink then rename.
            if dst.exists():
                dst.unlink()
            os.replace(tmp, dst)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return dst


def sync_run_dir_to_drive(local_run_dir: Path, drive_arm_dir: Path) -> Path:
    r"""Copy a completed local run directory to ``drive_arm_dir / local_run_dir.name`` safely."""
    drive_arm_dir.mkdir(parents=True, exist_ok=True)
    final_dir = drive_arm_dir / local_run_dir.name
    staging_dir = drive_arm_dir / f"._staging_{local_run_dir.name}_{os.getpid()}"
    if staging_dir.exists():
        shutil.rmtree(staging_dir, ignore_errors=True)
    shutil.copytree(local_run_dir, staging_dir)
    if final_dir.exists():
        shutil.rmtree(final_dir)
    try:
        os.replace(staging_dir, final_dir)
    except OSError:
        shutil.move(str(staging_dir), str(final_dir))
    return final_dir


def stage_resume_source_locally(
    source_run_dir: Path,
    checkpoint_path: Path,
    local_staging_root: Path,
) -> Path:
    r"""Copy a Drive-synced checkpoint and its sidecars onto fast local SSD before resuming."""
    if source_run_dir.resolve().is_relative_to(local_staging_root.resolve()):
        return checkpoint_path
    staged_run = local_staging_root / "_resume_stage" / source_run_dir.name
    staged_ckpt_dir = staged_run / "checkpoints"
    staged_ckpt_dir.mkdir(parents=True, exist_ok=True)
    staged_ckpt = staged_ckpt_dir / checkpoint_path.name
    if not staged_ckpt.is_file() or staged_ckpt.stat().st_size != checkpoint_path.stat().st_size:
        shutil.copy2(checkpoint_path, staged_ckpt)
    for sidecar in ("config.json", "metrics.csv", "provenance.json", "resume_provenance.json"):
        src = source_run_dir / sidecar
        if src.is_file():
            shutil.copy2(src, staged_run / sidecar)
    return staged_ckpt


class PeriodicCheckpointSyncer:
    r"""Background watcher that mirrors newly written ``checkpoints/step_<N>.pt`` to Google Drive."""

    def __init__(
        self,
        local_arm_dir: Path,
        drive_arm_dir: Optional[Path],
        label: str,
        *,
        poll_interval_s: float = 30.0,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.local_arm_dir = Path(local_arm_dir)
        self.drive_arm_dir = Path(drive_arm_dir) if drive_arm_dir is not None else None
        self.label = label
        self.poll_interval_s = max(0.5, float(poll_interval_s))
        self.logger = logger or logging.getLogger("colab_experiments")
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._last_synced: Optional[Tuple[int, int, int]] = None
        self.synced_steps: List[int] = []

    def sync_once(self) -> Optional[int]:
        r"""Check for a newer checkpoint under ``local_arm_dir`` and sync it to Drive; return step or None."""
        if self.drive_arm_dir is None or not self.local_arm_dir.is_dir():
            return None
        newest: Optional[Tuple[int, Path, Path]] = None
        for child in self.local_arm_dir.iterdir():
            if not child.is_dir() or child.name.startswith("."):
                continue
            if not _matches_label_dir(child.name, self.label):
                continue
            ckpt_dir = child / "checkpoints"
            if not ckpt_dir.is_dir():
                continue
            for ckpt in ckpt_dir.iterdir():
                match = _CHECKPOINT_RE.match(ckpt.name)
                if match is not None and ckpt.is_file():
                    step = int(match.group(1))
                    if newest is None or step > newest[0]:
                        newest = (step, ckpt, child)
        if newest is None:
            return None
        step, ckpt_path, run_dir = newest
        try:
            st = ckpt_path.stat()
        except OSError:
            return None
        fingerprint = (step, int(st.st_size), int(st.st_mtime_ns))
        if fingerprint == self._last_synced:
            return None

        drive_in_prog = self.drive_arm_dir / f"{_IN_PROGRESS_PREFIX}{self.label}"
        drive_ckpt_dir = drive_in_prog / "checkpoints"
        drive_ckpt_dir.mkdir(parents=True, exist_ok=True)
        try:
            sync_file_to_drive(ckpt_path, drive_ckpt_dir / ckpt_path.name)
            for sidecar in ("config.json", "metrics.csv", "provenance.json", "resume_provenance.json"):
                src = run_dir / sidecar
                if src.is_file():
                    sync_file_to_drive(src, drive_in_prog / sidecar)
            # Prune older checkpoints in the in-progress Drive folder to save Drive space.
            for old in drive_ckpt_dir.iterdir():
                if old.name != ckpt_path.name and _CHECKPOINT_RE.match(old.name):
                    old.unlink(missing_ok=True)
            self._last_synced = fingerprint
            self.synced_steps.append(step)
            self.logger.info("Synced checkpoint step_%d.pt -> %s", step, drive_in_prog)
            return step
        except OSError as exc:
            self.logger.warning("Periodic checkpoint sync skipped (will retry): %s", exc)
            return None

    def _loop(self) -> None:
        while not self._stop.wait(self.poll_interval_s):
            self.sync_once()

    def __enter__(self) -> "PeriodicCheckpointSyncer":
        if self.drive_arm_dir is not None:
            self._thread = threading.Thread(
                target=self._loop, name=f"drive-ckpt-sync-{self.label}", daemon=True
            )
            self._thread.start()
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(5.0, self.poll_interval_s))


def cleanup_in_progress_dir(drive_arm_dir: Optional[Path], label: str) -> None:
    if drive_arm_dir is None:
        return
    in_prog = Path(drive_arm_dir) / f"{_IN_PROGRESS_PREFIX}{label}"
    if in_prog.is_dir():
        shutil.rmtree(in_prog, ignore_errors=True)


# ================================================================================================
# METRICS EXTRACTION, PAIRED STATISTICS & MANIFEST / MARKDOWN / LATEX GENERATION
# ================================================================================================

def extract_run_metrics(run_dir: Path) -> Dict[str, Any]:
    r"""Extract headline test/validation metrics and provenance from one completed run directory."""
    run_dir = Path(run_dir)
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    test_results = (
        json.loads((run_dir / "test_results.json").read_text(encoding="utf-8"))
        if (run_dir / "test_results.json").is_file()
        else {}
    )
    config_rec = (
        json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        if (run_dir / "config.json").is_file()
        else {}
    )
    prov = (
        json.loads((run_dir / "provenance.json").read_text(encoding="utf-8"))
        if (run_dir / "provenance.json").is_file()
        else {}
    )
    best_ce = _finite_float(summary.get("test_best_ce"))
    if best_ce is None:
        best_ce = _finite_float(test_results.get("test_best_ce"))
    final_ce = _finite_float(summary.get("test_ce"))
    if final_ce is None:
        final_ce = _finite_float(test_results.get("test_ce"))
    selected_ce = best_ce if best_ce is not None else final_ce
    selected_source = "test_best_ce" if best_ce is not None else "test_ce"
    selected_ppl = math.exp(selected_ce) if selected_ce is not None else None
    selected_bpc = _finite_float(summary.get("test_best_bpc"))
    if selected_bpc is None:
        selected_bpc = _finite_float(summary.get("test_bpc"))

    raw_cfg = config_rec.get("config", config_rec) if isinstance(config_rec, dict) else {}
    seed = prov.get("seed", raw_cfg.get("seed"))
    data_seed = prov.get("data_seed", seed)
    return {
        "run_dir": str(run_dir),
        "run_name": run_dir.name,
        "dataset": config_rec.get("dataset"),
        "seed": int(seed) if isinstance(seed, int) and not isinstance(seed, bool) else None,
        "data_seed": int(data_seed) if isinstance(data_seed, int) and not isinstance(data_seed, bool) else None,
        "test_ce": selected_ce,
        "test_ppl": selected_ppl,
        "test_ce_source": selected_source,
        "test_final_ce": final_ce,
        "test_bpc": selected_bpc,
        "best_val_ppl": _finite_float(summary.get("best_val_ppl")),
        "n_steps": summary.get("n_steps"),
        "wall_time_s": _finite_float(summary.get("wall_time_s")),
        "n_params": config_rec.get("n_params"),
        "git_sha": prov.get("git_sha"),
        "git_dirty": prov.get("git_dirty"),
    }


def paired_delta_ce(
    arm_runs: Sequence[Mapping[str, Any]],
    ref_runs: Optional[Sequence[Mapping[str, Any]]] = None,
    *,
    ref_scalar_ce: Optional[float] = None,
) -> Dict[str, Any]:
    r"""Compute paired ``Delta CE = CE_arm - CE_ref`` mean and standard error across matching seeds."""
    deltas: List[float] = []
    per_pair: List[Dict[str, Any]] = []

    if ref_runs is not None:
        ref_by_pair: Dict[Tuple[Any, Any], float] = {}
        for row in ref_runs:
            ce = _finite_float(row.get("test_ce"))
            if ce is not None:
                ref_by_pair[(row.get("seed"), row.get("data_seed"))] = ce
        for row in arm_runs:
            ce = _finite_float(row.get("test_ce"))
            key = (row.get("seed"), row.get("data_seed"))
            if ce is not None and key in ref_by_pair:
                delta = ce - ref_by_pair[key]
                deltas.append(delta)
                per_pair.append({"seed": key[0], "data_seed": key[1], "delta_ce": delta})
    elif ref_scalar_ce is not None:
        for row in arm_runs:
            ce = _finite_float(row.get("test_ce"))
            if ce is not None:
                delta = ce - float(ref_scalar_ce)
                deltas.append(delta)
                per_pair.append({"seed": row.get("seed"), "data_seed": row.get("data_seed"), "delta_ce": delta})

    n = len(deltas)
    if n == 0:
        return {"n_paired": 0, "mean_delta_ce": None, "se_delta_ce": None, "per_pair": []}
    mean_d = sum(deltas) / n
    if n >= 2:
        var = sum((d - mean_d) ** 2 for d in deltas) / (n - 1)
        se_d: Optional[float] = math.sqrt(var / n)
    else:
        se_d = None
    return {"n_paired": n, "mean_delta_ce": mean_d, "se_delta_ce": se_d, "per_pair": per_pair}


def _aggregate_ce_ppl(runs: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    ces = [ce for r in runs if (ce := _finite_float(r.get("test_ce"))) is not None]
    ppls = [ppl for r in runs if (ppl := _finite_float(r.get("test_ppl"))) is not None]
    n = len(ces)
    if n == 0:
        return {"n": 0, "mean_ce": None, "sd_ce": None, "mean_ppl": None, "sd_ppl": None}
    mean_ce = sum(ces) / n
    sd_ce = math.sqrt(sum((x - mean_ce) ** 2 for x in ces) / (n - 1)) if n >= 2 else None
    mean_ppl = sum(ppls) / len(ppls) if ppls else math.exp(mean_ce)
    sd_ppl = math.sqrt(sum((x - mean_ppl) ** 2 for x in ppls) / (len(ppls) - 1)) if len(ppls) >= 2 else None
    return {"n": n, "mean_ce": mean_ce, "sd_ce": sd_ce, "mean_ppl": mean_ppl, "sd_ppl": sd_ppl}


def _fmt_val_err(mean: Optional[float], err: Optional[float], *, digits: int = 4, signed: bool = False) -> str:
    if mean is None:
        return "--"
    sign = "+" if signed else ""
    base = f"{mean:{sign}.{digits}f}"
    if err is None:
        return base
    return f"{base} +/- {err:.{digits}f}"


def _fmt_latex_val_err(
    mean: Optional[float], err: Optional[float], *, digits: int = 4, signed: bool = False
) -> str:
    if mean is None:
        return "--"
    sign = "+" if signed else ""
    base = f"{mean:{sign}.{digits}f}"
    if err is None:
        return f"${base}$"
    return f"${base} \\pm {err:.{digits}f}$"


def _latex_escape(text: str) -> str:
    return (
        text.replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("&", "\\&")
        .replace("%", "\\%")
        .replace("#", "\\#")
    )


def render_summary_markdown(manifest: Mapping[str, Any]) -> str:
    r"""Render ``colab_summary.md`` with Markdown tables, paired ``Delta CE +/- SE``, and LaTeX rows."""
    lines: List[str] = [
        "# VFE 3.0 Colab Experiment Summary",
        "",
        f"- **Updated:** `{manifest.get('updated_at', '')}`",
        f"- **Git HEAD:** `{manifest.get('git_sha', 'unknown')}` (dirty=`{manifest.get('git_dirty')}`)",
        f"- **Active suite:** `{manifest.get('suite', '')}`",
        "",
    ]

    suites_block = manifest.get("suites") or {}
    latex_rows: List[str] = []

    for suite_name, suite_data in suites_block.items():
        arms = suite_data.get("arms") or {}
        if not arms:
            continue
        lines.append(f"## Suite: `{suite_name}`")
        lines.append("")
        lines.append("| Arm | Dataset | Completed | Test CE (mean +/- SD) | Test PPL (mean +/- SD) | Paired Delta CE +/- SE |")
        lines.append("| --- | --- | ---: | ---: | ---: | ---: |")
        for slug, arm in arms.items():
            agg = arm.get("aggregate") or {}
            paired = arm.get("paired_vs_ref") or {}
            planned = int(arm.get("planned_seeds", 0))
            done_n = int(agg.get("n", 0))
            ce_str = _fmt_val_err(agg.get("mean_ce"), agg.get("sd_ce"), digits=4)
            ppl_str = _fmt_val_err(agg.get("mean_ppl"), agg.get("sd_ppl"), digits=2)
            delta_str = _fmt_val_err(
                paired.get("mean_delta_ce"), paired.get("se_delta_ce"), digits=4, signed=True
            )
            label = str(arm.get("arm_label", slug))
            dataset = str(arm.get("dataset", ""))
            lines.append(f"| {label} | `{dataset}` | {done_n}/{planned} | {ce_str} | {ppl_str} | {delta_str} |")
            latex_rows.append(
                f"{_latex_escape(label)} & \\texttt{{{_latex_escape(dataset)}}} & {done_n}/{planned} & "
                f"{_fmt_latex_val_err(agg.get('mean_ce'), agg.get('sd_ce'), digits=4)} & "
                f"{_fmt_latex_val_err(agg.get('mean_ppl'), agg.get('sd_ppl'), digits=2)} & "
                f"{_fmt_latex_val_err(paired.get('mean_delta_ce'), paired.get('se_delta_ce'), digits=4, signed=True)} \\\\"
            )
        lines.append("")

    posthoc = manifest.get("posthoc_f1_f4")
    if isinstance(posthoc, Mapping) and (posthoc.get("interventions") or posthoc.get("rescore")):
        lines.append("## Post-Hoc F1--F4 Role-Wise Frame Interventions")
        lines.append("")
        interventions = posthoc.get("interventions") or []
        if interventions:
            lines.append("| Checkpoint | Split | Full CE | F1_embed dCE | F2_attention dCE | F3_mlp dCE | F4_decode dCE | all_id dCE |")
            lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
            for rec in interventions:
                modes = rec.get("modes") or {}
                full_ce = _finite_float((modes.get("full") or {}).get("ce"))

                def _d(mode_name: str) -> str:
                    val = _finite_float((modes.get(mode_name) or {}).get("delta_ce_vs_full"))
                    return f"{val:+.4f}" if val is not None else "--"

                full_str = f"{full_ce:.4f}" if full_ce is not None else "--"
                lines.append(
                    f"| `{rec.get('run_name', '')}` | `{rec.get('split', '')}` | {full_str} | "
                    f"{_d('F1_embed')} | {_d('F2_attention')} | {_d('F3_mlp')} | {_d('F4_decode')} | "
                    f"{_d('all_frames_identity')} |"
                )
            lines.append("")
            lines.extend([
                "### Appendix F (`tab:interventions`) LaTeX Rows",
                "",
                "```latex",
                "% Checkpoint & Full CE & F1_embed & F2_attention & F3_mlp & F4_decode & all_frames_identity",
            ])
            for rec in interventions:
                modes = rec.get("modes") or {}
                full_ce = _finite_float((modes.get("full") or {}).get("ce"))
                full_tex = f"${full_ce:.4f}$" if full_ce is not None else "--"

                def _d_tex(mode_name: str) -> str:
                    val = _finite_float((modes.get(mode_name) or {}).get("delta_ce_vs_full"))
                    return f"${val:+.4f}$" if val is not None else "--"

                lines.append(
                    f"\\texttt{{{_latex_escape(str(rec.get('run_name', '')))}}} & {full_tex} & "
                    f"{_d_tex('F1_embed')} & {_d_tex('F2_attention')} & {_d_tex('F3_mlp')} & "
                    f"{_d_tex('F4_decode')} & {_d_tex('all_frames_identity')} \\\\"
                )
            lines.extend(["```", ""])
            notes: List[str] = []
            for rec in interventions:
                name = rec.get("run_name", "")
                if rec.get("error"):
                    notes.append(f"- `{name}`: failed, {rec['error']}")
                for mode_name, why in (rec.get("not_applicable") or {}).items():
                    notes.append(f"- `{name}` {mode_name}: not applicable ({why})")
            if notes:
                lines.extend(["Modes shown as `--`:", "", *notes, ""])

        rescore = posthoc.get("rescore")
        if isinstance(rescore, Mapping) and rescore.get("comparison_table"):
            lines.extend([
                "### Shared-Protocol Rescore Comparison",
                "",
                "```text",
                str(rescore["comparison_table"]).rstrip(),
                "```",
                "",
            ])

    h6_h7 = manifest.get("posthoc_h6_h7")
    if isinstance(h6_h7, Mapping) and h6_h7.get("reports"):
        reports = list(h6_h7["reports"])
        ks = sorted({int(k) for rep in reports for k in (rep.get("top_k") or {})})
        lines.append("## Post-Hoc H6/H7 Routing Interventions")
        lines.append("")
        lines.append("| Checkpoint | Split | Full CE | " + " | ".join(f"top-{k} dCE" for k in ks)
                     + " | largest head-ablation dCE |")
        lines.append("| --- | --- | ---: | " + " | ".join("---:" for _ in ks) + " | ---: |")
        skipped: List[str] = []
        for rep in reports:
            if rep.get("not_applicable"):
                skipped.append(f"- `{rep.get('run_name', '')}`: not applicable ({rep['not_applicable']})")
                continue
            top_k = {int(k): v for k, v in (rep.get("top_k") or {}).items()}
            cells = []
            for k in ks:
                val = _finite_float((top_k.get(k) or {}).get("delta_ce"))
                cells.append(f"{val:+.4f}" if val is not None else "--")
            ablations = [_finite_float(d) for row in (rep.get("by_layer") or {}).values()
                         for d in ((row or {}).get("ablate") or {}).values()]
            ablations = [a for a in ablations if a is not None]
            largest = f"{max(ablations):+.4f}" if ablations else "--"
            full_ce = _finite_float((rep.get("full") or {}).get("ce"))
            full_str = f"{full_ce:.4f}" if full_ce is not None else "--"
            lines.append(f"| `{rep.get('run_name', '')}` | `{rep.get('split', '')}` | {full_str} | "
                         + " | ".join(cells) + f" | {largest} |")
        lines.append("")
        if skipped:
            lines.extend(skipped + [""])

    h8 = manifest.get("posthoc_h8")
    if isinstance(h8, Mapping) and h8.get("reports"):
        lines.extend([
            "## Post-Hoc H8 Edge-Loop Holonomy",
            "",
            "Per layer, over path-weighted strict triangles: the edge-loop defect `||Q_ijk - I||_F` "
            "(`Q_ijk = E_jk E_ik^-1 E_ij g_j`; the triangle holonomy is conjugate to `Q_ijk e^L`, and `Q_ijk = I` "
            "on the pure-gauge control), the class defect `||(Q_ijk - I) e^L||_F / ||e^L||_F`, and the edge "
            "part `||E - I||_F`. The trace defect `tr((Q_ijk - I) e^L) / ||e^L||_F` and the log-det defect "
            "`log|det Q_ijk|` are class functions, zero on every holonomy conjugate to `e^L`; they are signed, so "
            "their root mean square is shown. The exponent norm is `max(||A_a B_b^T||_F, ||B_b^T A_a||_F)`, which the "
            "cap bounds, taken before the cap in the curved mode, and `Capped edges` is the share of sampled edges "
            "above the cap (`--` without a cap and on the pure-gauge control).",
            "",
            "| Checkpoint | Mode | Cap | Layer | Triangles | Loop defect q50 | Loop defect q90 | "
            "Class defect q50 | Edge part q50 | Trace defect rms | Log-det defect rms | Exponent norm q50 | "
            "Capped edges | Non-finite |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])

        def _sci(stat: Any, key: str) -> str:
            val = _finite_float(stat.get(key)) if isinstance(stat, Mapping) else None
            return f"{val:.3e}" if val is not None else "--"

        def _share(value: Any) -> str:
            val = _finite_float(value)
            return f"{val:.1%}" if val is not None else "--"

        skipped: List[str] = []
        for rec in h8["reports"]:
            if rec.get("not_applicable"):
                skipped.append(f"- `{rec.get('run_name', '')}`: {rec['not_applicable']}")
                continue
            cap = _finite_float(rec.get("max_norm"))
            for row in rec.get("layers") or []:
                lines.append(
                    f"| `{rec.get('run_name', '')}` | `{rec.get('mode', '')}` | "
                    f"{f'{cap:g}' if cap is not None else '--'} | {row.get('layer', '')} | "
                    f"{row.get('n_triangles', '')} | {_sci(row.get('edge_loop_defect'), 'q50')} | "
                    f"{_sci(row.get('edge_loop_defect'), 'q90')} | {_sci(row.get('class_defect'), 'q50')} | "
                    f"{_sci(row.get('edge_part_norm'), 'q50')} | {_sci(row.get('trace_defect'), 'rms')} | "
                    f"{_sci(row.get('logdet_defect'), 'rms')} | {_sci(row.get('exponent_norm'), 'q50')} | "
                    f"{_share(row.get('capped_fraction'))} | {row.get('n_nonfinite', '--')} |"
                )
        lines.append("")
        if skipped:
            lines.extend(["Not applicable:", "", *skipped, ""])

    if latex_rows:
        lines.extend([
            "## Paper-Ready LaTeX Table Rows (`booktabs`)",
            "",
            "```latex",
            "% Arm & Dataset & Seeds & Test CE & Test PPL & Delta CE +/- SE",
            *latex_rows,
            "```",
            "",
        ])

    return "\n".join(lines)


def load_existing_manifest(local_work_dir: Path, drive_sync_dir: Optional[Path]) -> Dict[str, Any]:
    for root in [p for p in (drive_sync_dir, local_work_dir) if p is not None]:
        candidate = Path(root) / _MANIFEST_FILE
        if candidate.is_file():
            try:
                data = json.loads(candidate.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except (OSError, ValueError):
                continue
    return {"schema_version": 1, "suites": {}, "posthoc_f1_f4": {}}


def update_manifest_and_summary(
    local_work_dir: Path,
    drive_sync_dir: Optional[Path],
    manifest: Dict[str, Any],
) -> Tuple[Path, Path]:
    r"""Atomically write ``colab_manifest.json`` and ``colab_summary.md`` locally and sync to Drive."""
    local_work_dir = Path(local_work_dir)
    local_work_dir.mkdir(parents=True, exist_ok=True)
    sha, is_dirty, _ = git_working_tree_status(ROOT)
    manifest["updated_at"] = datetime.now().isoformat(timespec="seconds")
    manifest["git_sha"] = sha
    manifest["git_dirty"] = is_dirty

    manifest_path = local_work_dir / _MANIFEST_FILE
    summary_path = local_work_dir / _SUMMARY_FILE

    tmp_m = manifest_path.with_suffix(".json.tmp")
    tmp_m.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    os.replace(tmp_m, manifest_path)

    summary_md = render_summary_markdown(manifest)
    tmp_s = summary_path.with_suffix(".md.tmp")
    tmp_s.write_text(summary_md, encoding="utf-8")
    os.replace(tmp_s, summary_path)

    if drive_sync_dir is not None:
        sync_file_to_drive(manifest_path, Path(drive_sync_dir) / _MANIFEST_FILE)
        sync_file_to_drive(summary_path, Path(drive_sync_dir) / _SUMMARY_FILE)
    return manifest_path, summary_path


def refresh_suite_manifest_entry(
    manifest: Dict[str, Any],
    specs: Sequence[RunSpec],
    search_roots: Sequence[Path],
) -> None:
    r"""Scan ``search_roots`` for completed runs of ``specs`` and recompute aggregates + paired deltas."""
    by_suite: Dict[str, List[RunSpec]] = {}
    for spec in specs:
        by_suite.setdefault(spec.suite, []).append(spec)

    manifest.setdefault("suites", {})
    for suite_name, suite_specs in by_suite.items():
        arms_out: Dict[str, Any] = {}
        runs_by_slug: Dict[str, List[Dict[str, Any]]] = {}

        for spec in suite_specs:
            completed_metrics: List[Dict[str, Any]] = []
            for seed, data_seed in spec.seeds:
                found = find_completed_run(search_roots, spec.suite, spec.arm_slug, seed, data_seed)
                if found is not None:
                    m = extract_run_metrics(found)
                    m["seed"] = seed
                    m["data_seed"] = data_seed
                    completed_metrics.append(m)
            runs_by_slug[spec.arm_slug] = completed_metrics
            arms_out[spec.arm_slug] = {
                "arm_label": spec.arm_label,
                "kind": spec.kind,
                "dataset": spec.dataset,
                "planned_seeds": len(spec.seeds),
                "seeds": [list(p) for p in spec.seeds],
                "reference_slug": spec.reference_slug,
                "reference_ce": spec.reference_ce,
                "notes": list(spec.notes),
                "params": spec.params,
                "runs": completed_metrics,
                "aggregate": _aggregate_ce_ppl(completed_metrics),
                "paired_vs_ref": {"n_paired": 0, "mean_delta_ce": None, "se_delta_ce": None, "per_pair": []},
            }

        for spec in suite_specs:
            arm_entry = arms_out[spec.arm_slug]
            if spec.reference_slug and spec.reference_slug in runs_by_slug:
                arm_entry["paired_vs_ref"] = paired_delta_ce(
                    runs_by_slug[spec.arm_slug], runs_by_slug[spec.reference_slug]
                )
            elif spec.reference_ce is not None:
                arm_entry["paired_vs_ref"] = paired_delta_ce(
                    runs_by_slug[spec.arm_slug], ref_scalar_ce=spec.reference_ce
                )

        # Merge, not replace: a later invocation of the suite can build other arms (tier1_corpora with another
        # second_corpus), and the arms of earlier invocations stay indexed with their last refreshed entries.
        suite_entry = manifest["suites"].setdefault(suite_name, {})
        suite_entry.setdefault("arms", {}).update(arms_out)


# ================================================================================================
# POST-HOC F1-F4 & SHARED-PROTOCOL RESCORE SUITE
# ================================================================================================

def _is_vfe_run_dir(run_dir: Path) -> bool:
    r"""True unless ``config.json`` explicitly declares a non-VFE ``model_family`` (e.g. baseline)."""
    cfg_path = run_dir / "config.json"
    if not cfg_path.is_file():
        return True
    try:
        payload = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return True
    raw = payload.get("config", payload) if isinstance(payload, dict) else {}
    if isinstance(raw, dict):
        family = raw.get("model_family")
        if family is not None and family != "vfe":
            return False
    return True


def discover_posthoc_checkpoints(cfg: Mapping[str, Any], search_roots: Sequence[Path]) -> List[Path]:
    r"""Resolve explicit ``posthoc_checkpoints`` or auto-discover VFE checkpoints in ``search_roots``."""
    explicit = cfg.get("posthoc_checkpoints") or []
    if explicit:
        return [Path(p) for p in explicit]
    found: List[Path] = []
    seen: set[str] = set()
    for root in search_roots:
        if not Path(root).is_dir():
            continue
        for summary_file in sorted(Path(root).rglob("summary.json")):
            run_dir = summary_file.parent
            if not ((run_dir / "best_model.pt").is_file() or (run_dir / "final_model.pt").is_file()):
                continue
            if not _is_vfe_run_dir(run_dir):
                continue
            key = str(run_dir.resolve())
            if key not in seen:
                seen.add(key)
                found.append(run_dir)
    return found


def _reusable_f1_f4_report(path: Path, split: str, seq_len: int, eval_stride: int) -> Optional[Dict[str, Any]]:
    r"""The saved F1-F4 report at ``path`` if it was scored under the current schema and protocol, else None.

    A report without the current ``intervention_schema`` predates the not-applicable guards of
    :func:`vfe3.frame_interventions.inapplicable_reasons` and may carry undefined channel deltas, so it is rescored.
    """
    from vfe3.frame_interventions import INTERVENTION_SCHEMA

    if not path.is_file():
        return None
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(report, dict):
        return None
    protocol = report.get("protocol") or {}
    if (report.get("intervention_schema") != INTERVENTION_SCHEMA or report.get("split") != split
            or protocol.get("seq_len") != seq_len or protocol.get("eval_stride") != eval_stride
            or not isinstance(report.get("modes"), dict)):
        return None
    return report


def run_posthoc_f1_f4_suite(
    cfg: Mapping[str, Any],
    *,
    local_work_dir: Path,
    drive_sync_dir: Optional[Path],
    manifest: Dict[str, Any],
    logger: logging.Logger,
) -> Dict[str, Any]:
    r"""Run F1-F4 role-wise frame interventions and shared-protocol rescore across checkpoints."""
    from vfe3.frame_interventions import run_checkpoint_f1_f4, run_shared_protocol_rescore

    search_roots = [p for p in (drive_sync_dir, local_work_dir) if p is not None]
    checkpoints = discover_posthoc_checkpoints(cfg, search_roots)
    if not checkpoints:
        logger.warning(
            "posthoc_f1_f4: no checkpoints configured or discovered under %s",
            [str(p) for p in search_roots],
        )
        return {"interventions": [], "rescore": None}

    device = cfg.get("device") or ("cuda" if _cuda_available() else "cpu")
    split = str(cfg.get("posthoc_split", "validation"))
    rescore_split = str(cfg.get("posthoc_rescore_split", "test"))
    max_seq_len = int(cfg.get("posthoc_max_seq_len", 256))
    eval_stride = int(cfg.get("posthoc_eval_stride", 64))

    posthoc_dir = local_work_dir / "posthoc_f1_f4"
    posthoc_dir.mkdir(parents=True, exist_ok=True)

    interventions: List[Dict[str, Any]] = []
    for run_dir in checkpoints:
        out_json = posthoc_dir / f"{run_dir.name}_frame_interventions_{split}.json"
        candidates = [out_json] + ([Path(drive_sync_dir) / "posthoc_f1_f4" / out_json.name] if drive_sync_dir else [])
        cached = next((r for r in (_reusable_f1_f4_report(p, split, max_seq_len, eval_stride) for p in candidates)
                       if r is not None), None)
        if cached is not None:
            logger.info("REUSE scored F1-F4 report for %s (split=%s)", run_dir, split)
            interventions.append({"run_dir": str(run_dir), "run_name": run_dir.name, "split": split,
                                  "reused": True, **cached})
            continue
        logger.info("Running F1-F4 interventions on %s (split=%s)...", run_dir, split)
        try:
            result = run_checkpoint_f1_f4(
                run_dir,
                split=split,
                max_seq_len=max_seq_len,
                eval_stride=eval_stride,
                device=device,
                out_path=out_json,
            )
        except Exception as exc:
            # One checkpoint's failure is logged with its traceback and recorded; the others are still scored.
            logger.exception("F1-F4 interventions failed on %s", run_dir)
            interventions.append({"run_dir": str(run_dir), "run_name": run_dir.name, "split": split,
                                  "error": f"{type(exc).__name__}: {exc}"})
            continue
        record = {"run_dir": str(run_dir), "run_name": run_dir.name, "split": split, **result}
        interventions.append(record)
        if drive_sync_dir is not None and out_json.is_file():
            sync_file_to_drive(out_json, Path(drive_sync_dir) / "posthoc_f1_f4" / out_json.name)

    rescore_out = posthoc_dir / f"shared_protocol_rescore_{rescore_split}.json"
    logger.info(
        "Running shared-protocol rescore on %d checkpoint(s) (split=%s, L=%d, stride=%d)...",
        len(checkpoints), rescore_split, max_seq_len, eval_stride,
    )
    try:
        rescore = run_shared_protocol_rescore(
            checkpoints,
            max_seq_len=max_seq_len,
            eval_stride=eval_stride,
            split=rescore_split,
            device=device,
            out_path=rescore_out,
            overwrite=True,
        )
    except Exception as exc:
        logger.exception("shared-protocol rescore failed")
        rescore = {"error": f"{type(exc).__name__}: {exc}"}
    if drive_sync_dir is not None and rescore_out.is_file():
        sync_file_to_drive(rescore_out, Path(drive_sync_dir) / "posthoc_f1_f4" / rescore_out.name)

    payload = {"interventions": interventions, "rescore": rescore}
    manifest["posthoc_f1_f4"] = payload
    update_manifest_and_summary(local_work_dir, drive_sync_dir, manifest)
    return payload


def run_posthoc_h6_h7_suite(
    cfg: Mapping[str, Any],
    *,
    local_work_dir: Path,
    drive_sync_dir: Optional[Path],
    manifest: Dict[str, Any],
    logger: logging.Logger,
) -> Dict[str, Any]:
    r"""Run the H6 truncations and H7 head ablations and exchanges (:mod:`vfe3.posthoc.head_routing`)."""
    from vfe3.posthoc.head_routing import run_checkpoint_h6_h7
    from vfe3.posthoc.interventions import NotApplicable

    search_roots = [p for p in (drive_sync_dir, local_work_dir) if p is not None]
    checkpoints = discover_posthoc_checkpoints(cfg, search_roots)
    if not checkpoints:
        logger.warning("posthoc_h6_h7: no checkpoints configured or discovered under %s",
                       [str(p) for p in search_roots])
        return {"reports": []}

    device = cfg.get("device") or ("cuda" if _cuda_available() else "cpu")
    split = str(cfg.get("posthoc_split", "validation"))
    max_windows = cfg.get("posthoc_max_windows")
    posthoc_dir = local_work_dir / "posthoc_h6_h7"
    posthoc_dir.mkdir(parents=True, exist_ok=True)

    reports: List[Dict[str, Any]] = []
    for run_dir in checkpoints:
        out_json = posthoc_dir / f"{run_dir.name}_head_routing_{split}.json"
        logger.info("Running H6/H7 routing edits on %s (split=%s)...", run_dir, split)
        try:
            result = run_checkpoint_h6_h7(
                run_dir,
                split=split,
                max_seq_len=int(cfg.get("posthoc_max_seq_len", 256)),
                eval_stride=int(cfg.get("posthoc_eval_stride", 64)),
                device=device,
                k_values=tuple(int(k) for k in cfg.get("posthoc_k_values") or (1, 2, 4, 8, 16, 32)),
                max_windows=None if max_windows is None else int(max_windows),
                out_path=out_json,
            )
        except NotApplicable as exc:
            # A minimal-agent or edge-link checkpoint has no kernel weights to edit; recorded, not run.
            logger.info("SKIP %s: %s", run_dir, exc)
            reports.append({"run_dir": str(run_dir), "run_name": run_dir.name, "split": split,
                            "not_applicable": str(exc)})
            continue
        reports.append({"run_dir": str(run_dir), "run_name": run_dir.name, "split": split,
                        "out_path": str(out_json), "full": result["full"], "top_k": result["top_k"],
                        "by_layer": result["by_layer"]})
        if drive_sync_dir is not None and out_json.is_file():
            sync_file_to_drive(out_json, Path(drive_sync_dir) / "posthoc_h6_h7" / out_json.name)

    payload = {"reports": reports}
    manifest["posthoc_h6_h7"] = payload
    update_manifest_and_summary(local_work_dir, drive_sync_dir, manifest)
    return payload


def _run_config_value(run_dir: Path, key: str) -> Any:
    r"""``key`` of the model configuration in ``run_dir/config.json`` (nested under ``config`` or flat), else None."""
    cfg_path = Path(run_dir) / "config.json"
    if not cfg_path.is_file():
        return None
    try:
        payload = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    raw = payload.get("config", payload) if isinstance(payload, dict) else {}
    return raw.get(key) if isinstance(raw, dict) else None


def discover_edge_link_checkpoints(cfg: Mapping[str, Any], search_roots: Sequence[Path]) -> List[Path]:
    r"""The checkpoints ``posthoc_h8`` scores: explicit ``posthoc_checkpoints``, or the completed edge-link arms.

    Auto-discovery keeps a run when its ``config.json`` has ``content_link_edges`` on and its arm folder is a
    slug of :data:`RECEIVER_LINK_ARMS`, so the reference arm and the runs under a superseded slug are left out
    before any checkpoint is loaded. An explicit list is returned as given.
    """
    if cfg.get("posthoc_checkpoints"):
        return [Path(p) for p in cfg["posthoc_checkpoints"]]
    return [run_dir for run_dir in discover_posthoc_checkpoints(cfg, search_roots)
            if run_dir.parent.name in RECEIVER_LINK_ARMS
            and _run_config_value(run_dir, "content_link_edges") not in (None, "off")]


def run_posthoc_h8_suite(
    cfg: Mapping[str, Any],
    *,
    local_work_dir: Path,
    drive_sync_dir: Optional[Path],
    manifest: Dict[str, Any],
    logger: logging.Logger,
) -> Dict[str, Any]:
    r"""Measure the edge-loop holonomy of the edge-link checkpoints (:mod:`vfe3.posthoc.edge_holonomy`)."""
    from vfe3.posthoc.edge_holonomy import run_checkpoint_edge_holonomy
    from vfe3.posthoc.interventions import NotApplicable

    search_roots = [p for p in (drive_sync_dir, local_work_dir) if p is not None]
    checkpoints = discover_edge_link_checkpoints(cfg, search_roots)
    if not checkpoints:
        logger.warning("posthoc_h8: no edge-link checkpoints configured or discovered under %s",
                       [str(p) for p in search_roots])
        return {"reports": []}

    device = cfg.get("device") or ("cuda" if _cuda_available() else "cpu")
    split = str(cfg.get("posthoc_split", "validation"))
    max_windows = cfg.get("posthoc_h8_windows", 64)
    posthoc_dir = local_work_dir / "posthoc_h8"
    posthoc_dir.mkdir(parents=True, exist_ok=True)

    reports: List[Dict[str, Any]] = []
    for run_dir in checkpoints:
        out_json = posthoc_dir / f"{run_dir.name}_edge_holonomy_{split}.json"
        logger.info("Measuring the H8 edge-loop holonomy of %s (split=%s)...", run_dir, split)
        try:
            result = run_checkpoint_edge_holonomy(
                run_dir,
                split=split,
                max_seq_len=int(cfg.get("posthoc_max_seq_len", 256)),
                eval_stride=int(cfg.get("posthoc_eval_stride", 64)),
                device=device,
                n_triangles=int(cfg.get("posthoc_h8_triangles", 256)),
                max_windows=None if max_windows is None else int(max_windows),
                out_path=out_json,
            )
        except NotApplicable as exc:
            # A checkpoint without edge links has the shared holonomy class on every triangle; recorded, not run.
            logger.info("SKIP %s: %s", run_dir, exc)
            reports.append({"run_dir": str(run_dir), "run_name": run_dir.name, "split": split,
                            "not_applicable": str(exc)})
            continue
        reports.append({"run_dir": str(run_dir), "run_name": run_dir.name, "split": split,
                        "out_path": str(out_json), "mode": result.get("mode"), "max_norm": result.get("max_norm"),
                        "layers": result["layers"]})
        if drive_sync_dir is not None and out_json.is_file():
            sync_file_to_drive(out_json, Path(drive_sync_dir) / "posthoc_h8" / out_json.name)

    payload = {"reports": reports}
    manifest["posthoc_h8"] = payload
    update_manifest_and_summary(local_work_dir, drive_sync_dir, manifest)
    return payload


# ================================================================================================
# EXECUTION DRIVER
# ================================================================================================

def _cuda_available() -> bool:
    import torch

    return torch.cuda.device_count() > 0


def format_dry_run_plan(suite_name: str, specs: Sequence[RunSpec], cfg: Mapping[str, Any]) -> str:
    local_dir, drive_dir = resolve_paths(cfg)
    lines = [
        "=" * 108,
        f"VFE 3.0 Colab Experiment Plan | suite={suite_name!r} | DRY_RUN={cfg['dry_run']}",
        f"  local_work_dir : {local_dir}",
        f"  drive_sync_dir : {drive_dir}",
        f"  clean_git_guard: {cfg['require_clean_git']}",
        "-" * 108,
        f"{'suite':22s} {'arm_slug':34s} {'kind':8s} {'dataset':22s} {'steps':>7s} {'params':>12s} {'seeds'}",
        "-" * 108,
    ]
    for spec in specs:
        params_total = f"{spec.params['total']:,}" if spec.params and "total" in spec.params else "-"
        lines.append(
            f"{spec.suite:22s} {spec.arm_slug[:34]:34s} {spec.kind:8s} {spec.dataset[:22]:22s} "
            f"{int(spec.cfg.max_steps):>7d} {params_total:>12s} {spec.seeds}"
        )
        for note in spec.notes:
            lines.append(f"    note: {note}")
    lines.append("=" * 108)
    return "\n".join(lines)


def run_suite(
    cfg_override: Optional[Mapping[str, Any]] = None,
    *,
    env: Optional[Mapping[str, str]] = None,
    logger: Optional[logging.Logger] = None,
) -> Dict[str, Any]:
    r"""Resolve, validate, and (unless ``dry_run=True``) execute the selected Colab suite."""
    import paper_arms as pa
    from train_baseline import run_baseline
    from vfe3.experiment import run_vfe

    logger = logger or logging.getLogger("colab_experiments")
    cfg = effective_config(cfg_override, env=env)
    suite_name = str(cfg["suite"])
    local_work_dir, drive_sync_dir = resolve_paths(cfg)
    search_roots = [p for p in (drive_sync_dir, local_work_dir) if p is not None]

    specs = build_suite_specs(suite_name, cfg, compute_counts=True)
    plan_text = format_dry_run_plan(suite_name, specs, cfg)
    print(plan_text, flush=True)

    if cfg["dry_run"]:
        if suite_name in POSTHOC_SUITES:
            discover = discover_edge_link_checkpoints if suite_name == "posthoc_h8" else discover_posthoc_checkpoints
            ckpts = discover(cfg, search_roots)
            print(f"DRY_RUN {suite_name} checkpoints ({len(ckpts)}): {[str(c) for c in ckpts]}", flush=True)
        return {"dry_run": True, "suite": suite_name, "n_specs": len(specs)}

    if cfg["require_clean_git"] and suite_name not in POSTHOC_SUITES:
        require_clean_git_tree(ROOT)

    manifest = load_existing_manifest(local_work_dir, drive_sync_dir)
    manifest["suite"] = suite_name

    if suite_name == "posthoc_f1_f4":
        return run_posthoc_f1_f4_suite(
            cfg,
            local_work_dir=local_work_dir,
            drive_sync_dir=drive_sync_dir,
            manifest=manifest,
            logger=logger,
        )
    if suite_name == "posthoc_h6_h7":
        return run_posthoc_h6_h7_suite(
            cfg,
            local_work_dir=local_work_dir,
            drive_sync_dir=drive_sync_dir,
            manifest=manifest,
            logger=logger,
        )
    if suite_name == "posthoc_h8":
        return run_posthoc_h8_suite(
            cfg,
            local_work_dir=local_work_dir,
            drive_sync_dir=drive_sync_dir,
            manifest=manifest,
            logger=logger,
        )

    device = cfg.get("device") or ("cuda" if _cuda_available() else "cpu")
    poll_s = float(cfg.get("checkpoint_sync_poll_s", 30.0))

    refresh_suite_manifest_entry(manifest, specs, search_roots)
    update_manifest_and_summary(local_work_dir, drive_sync_dir, manifest)

    for spec in specs:
        local_arm_dir = _arm_dir_for(local_work_dir, spec.suite, spec.arm_slug)
        drive_arm_dir = _arm_dir_for(drive_sync_dir, spec.suite, spec.arm_slug) if drive_sync_dir else None
        local_arm_dir.mkdir(parents=True, exist_ok=True)

        for seed, data_seed in spec.seeds:
            label = run_label(spec.arm_slug, seed, data_seed)
            done = find_completed_run(search_roots, spec.suite, spec.arm_slug, seed, data_seed)
            if done is not None:
                logger.info("SKIP completed [%s/%s] (%d, %d): %s", spec.suite, spec.arm_slug, seed, data_seed, done)
                continue

            if spec.kind == "vfe":
                resume_ckpt: Optional[Path] = None
                resumed = find_resumable_checkpoint(
                    search_roots, spec.suite, spec.arm_slug, seed, data_seed, max_steps=int(spec.cfg.max_steps)
                )
                if resumed is not None:
                    r_step, r_ckpt, r_src_dir = resumed
                    resume_ckpt = stage_resume_source_locally(r_src_dir, r_ckpt, local_work_dir)
                    logger.info(
                        "RESUME [%s/%s] (%d, %d) from step %d (%s)",
                        spec.suite, spec.arm_slug, seed, data_seed, r_step, resume_ckpt,
                    )
                else:
                    logger.info(
                        "TRAIN VFE [%s/%s] (%d, %d) on %s (%d steps)",
                        spec.suite, spec.arm_slug, seed, data_seed, spec.dataset, int(spec.cfg.max_steps),
                    )
                with PeriodicCheckpointSyncer(
                    local_arm_dir, drive_arm_dir, label, poll_interval_s=poll_s, logger=logger
                ):
                    run_dir = run_vfe(
                        spec.cfg,
                        dataset=spec.dataset,
                        out_root=local_arm_dir,
                        seed=seed,
                        data_seed=data_seed,
                        label=label,
                        device=device,
                        logger=logger,
                        resume_from=resume_ckpt,
                    )
                if resume_ckpt is not None:
                    stitched = pa.stitch_resumed_metrics(run_dir)
                    if stitched:
                        logger.info("Stitched %d pre-resume rows into %s/metrics.csv", stitched, run_dir.name)
            else:
                logger.info(
                    "TRAIN Baseline [%s/%s] (%d, %d) on %s (%d steps)",
                    spec.suite, spec.arm_slug, seed, data_seed, spec.dataset, int(spec.cfg.max_steps),
                )
                run_dir = run_baseline(
                    spec.cfg,
                    dataset=spec.dataset,
                    out_root=local_arm_dir,
                    seed=seed,
                    data_seed=data_seed,
                    label=label,
                    device=device,
                    logger=logger,
                )

            if drive_arm_dir is not None and is_run_completed(run_dir):
                synced_dir = sync_run_dir_to_drive(run_dir, drive_arm_dir)
                cleanup_in_progress_dir(drive_arm_dir, label)
                logger.info("Synced completed run -> %s", synced_dir)

            refresh_suite_manifest_entry(manifest, specs, search_roots)
            update_manifest_and_summary(local_work_dir, drive_sync_dir, manifest)

    return manifest


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    run_suite()
    return 0


if __name__ == "__main__":
    sys.exit(main())
