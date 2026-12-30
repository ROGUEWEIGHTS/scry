# Depends on: __future__, math, pathlib, time, typing, numpy, scipy.sparse.linalg, scry.{attention_layout,io_safetensors,loop_scan,norm_fold,recurrence_geometry}.
# Provides: Pure-CPU zero-data HF Transformer recurrence scanner (`scan_hf_recurrence`, `scan_checkpoint_recurrence`) and deterministic O(D)-covariant residual basis helpers (`top_eigh_cols`, `readout_top_right_basis`, `build_canonical_basis`, `default_schedules`).
"""Pure-CPU zero-data recurrent computation scanner for standard HF Transformers."""

from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Any

import numpy as np
from scipy.sparse.linalg import ArpackNoConvergence, eigsh

from .attention_layout import projection_loaders as _projection_loaders
from .io_safetensors import list_tensor_keys, load_tensor_f32
from .loop_scan import _is_loom_vresloop_dir
from .norm_fold import make_checkpoint_attn_norm_loader, make_checkpoint_norm_loader
from .recurrence_geometry import (
    analyze_noncommutative_core,
    analyze_schedule_geometry,
    discover_recurrent_windows,
    project_ov_operator,
    swiglu_stein_jacobian,
)


def top_eigh_cols(sym_mat: np.ndarray, k: int) -> np.ndarray:
    """Deterministic top-k eigenvectors of a symmetric PSD matrix in descending order."""
    n = sym_mat.shape[0]
    k_eff = min(max(1, int(k)), n)
    if n >= 512 and k_eff * 4 < n:
        try:
            vals, vecs = eigsh(
                sym_mat, k=k_eff, which="LA", tol=1e-10,
                v0=np.ones(n, dtype=np.float64) / math.sqrt(float(n)),
            )
            order = np.argsort(vals)[::-1]
            return np.ascontiguousarray(vecs[:, order])
        except (ArpackNoConvergence, RuntimeError):
            pass
    vals, vecs = np.linalg.eigh(sym_mat)
    order = np.argsort(vals)[::-1][:k_eff]
    return np.ascontiguousarray(vecs[:, order])


def readout_top_right_basis(w_readout: np.ndarray, k: int) -> np.ndarray:
    """Exact top-k right singular vectors of `(V, D)` readout matrix via chunked `(D, D)` Gram."""
    w = np.asarray(w_readout, dtype=np.float32)
    v_size, d_model = w.shape
    gram = np.zeros((d_model, d_model), dtype=np.float64)
    chunk = 8192
    for s0 in range(0, v_size, chunk):
        blk = w[s0 : s0 + chunk].astype(np.float64, copy=False)
        gram += blk.T @ blk
    return top_eigh_cols(0.5 * (gram + gram.T), k)


def build_canonical_basis(
    write_gram: np.ndarray,
    *,
    readout_basis_full: np.ndarray | None,
    rank: int,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Build deterministic O(D)-covariant orthonormal basis Q (D, r) and projected readout R_out."""
    d_model = write_gram.shape[0]
    r_tot = min(int(rank), d_model)
    wg = 0.5 * (write_gram + write_gram.T)
    if readout_basis_full is not None and readout_basis_full.shape[1] > 0:
        q_r, _ = np.linalg.qr(readout_basis_full, mode="reduced")
        k_r = min(q_r.shape[1], max(1, r_tot // 2))
        q_r = q_r[:, :k_r]
        rem = r_tot - k_r
        if rem > 0:
            proj = wg - q_r @ (q_r.T @ wg)
            proj = proj - (proj @ q_r) @ q_r.T
            q_w = top_eigh_cols(0.5 * (proj + proj.T), rem)
            q_all, _ = np.linalg.qr(np.concatenate([q_r, q_w], axis=1), mode="reduced")
        else:
            q_all = q_r
        return q_all, q_all.T @ q_r
    return top_eigh_cols(wg, r_tot), None


def default_schedules(n_core: int) -> dict[str, tuple[int, ...]]:
    if n_core == 4:
        return {"414": (4, 1, 4), "441": (4, 4, 1), "144": (1, 4, 4), "333": (3, 3, 3), "444": (4, 4, 4), "4": (4,)}
    if n_core == 2:
        return {"212": (2, 1, 2), "221": (2, 2, 1), "122": (1, 2, 2), "222": (2, 2, 2), "2": (2,)}
    if n_core == 3:
        return {"313": (3, 1, 3), "331": (3, 3, 1), "133": (1, 3, 3), "222": (2, 2, 2), "333": (3, 3, 3)}
    return {
        "full_mid_full": (n_core, 1, n_core),
        "full_full_last": (n_core, n_core, 1),
        "last_full_full": (1, n_core, n_core),
        "uniform_full": (n_core, n_core, n_core),
    }


def _try_load_hf_readout(model_dir: Path, keys: set[str]) -> np.ndarray | None:
    for cand in ("lm_head.weight", "model.embed_tokens.weight", "model.language_model.embed_tokens.weight"):
        if cand in keys:
            return load_tensor_f32(model_dir, cand)
    return None


def scan_hf_recurrence(
    model_dir: Path,
    *,
    window_size: int = 4,
    subspace_rank: int = 64,
    include_mlp: bool = True,
    fold_norms: bool = True,
    eta_eval: float = 0.25,
) -> dict[str, Any]:
    """Zero-data recurrent window discovery & noncommutative schedule geometry on a local HF checkpoint."""
    from .cli import parse_model_config

    t0 = time.time()
    mdir = Path(model_dir).expanduser()
    meta = parse_model_config(mdir)
    layers = list(meta["full_attention_layers"])
    d_model, n_heads, n_kv = int(meta["d_model"]), int(meta["n_heads"]), int(meta["n_kv_heads"])
    if len(layers) < window_size:
        raise ValueError(f"Only {len(layers)} full-attention layers < window_size={window_size}")

    load_attn, load_mlp = _projection_loaders(mdir, meta, load_tensor_fn=load_tensor_f32)
    load_anorm = make_checkpoint_attn_norm_loader(load_tensor_f32, mdir, meta) if fold_norms else None
    load_mnorm = make_checkpoint_norm_loader(load_tensor_f32, mdir, meta) if (fold_norms and include_mlp) else None
    all_keys = set(list_tensor_keys(mdir))

    w_read = _try_load_hf_readout(mdir, all_keys)
    q_read_full = readout_top_right_basis(w_read, min(32, subspace_rank // 2)) if w_read is not None else None
    del w_read

    write_gram = np.zeros((d_model, d_model), dtype=np.float64)
    for li in layers:
        wo = load_attn(li, "o_proj").astype(np.float64, copy=False)
        n2 = float(np.sum(wo * wo))
        if n2 > 1e-30:
            write_gram += (wo @ wo.T) / n2
    q_basis, r_out = build_canonical_basis(write_gram, readout_basis_full=q_read_full, rank=subspace_rank)
    del write_gram, q_read_full

    ov_deltas: list[np.ndarray] = []
    full_deltas: list[np.ndarray] = []
    mlp_used = False
    for li in layers:
        wv, wo = load_attn(li, "v_proj"), load_attn(li, "o_proj")
        an = load_anorm(li) if load_anorm is not None else {}
        a_ov = project_ov_operator(
            wv, wo, n_heads, n_kv,
            basis=q_basis,
            pre_norm=an.get("pre_norm"),
            post_norm=an.get("post_norm"),
            gemma_unit_offset=bool(an.get("gemma_unit_offset", False)),
        )
        ov_deltas.append(a_ov)
        if include_mlp:
            try:
                wg, wu, wd = load_mlp(li)
                mn = load_mnorm(li) if load_mnorm is not None else {}
                j_mlp = swiglu_stein_jacobian(
                    wg, wu, wd,
                    basis=q_basis,
                    pre_norm=mn.get("pre_norm"),
                    post_norm=mn.get("post_norm"),
                    gemma_unit_offset=bool(mn.get("gemma_unit_offset", False)),
                )
                full_deltas.append(a_ov + j_mlp + j_mlp @ a_ov)
                mlp_used = True
            except (KeyError, ValueError):
                full_deltas.append(a_ov.copy())
        else:
            full_deltas.append(a_ov.copy())

    win_ov = discover_recurrent_windows(ov_deltas, window_size=window_size, readout_basis=r_out, eta_eval=eta_eval)
    win_full = discover_recurrent_windows(full_deltas, window_size=window_size, readout_basis=r_out, eta_eval=eta_eval) if mlp_used else None
    for rep in (win_ov, win_full):
        if rep is not None:
            for row in rep["windows"]:
                a_i, b_i = row["window"]
                row["physical_window"] = [int(layers[a_i]), int(layers[b_i])]

    eye_r = np.eye(q_basis.shape[1], dtype=np.float64)
    scheds = default_schedules(window_size)
    mid_idx = max(0, (len(layers) - window_size) // 2)
    active_deltas = full_deltas if mlp_used else ov_deltas
    mid_ops = [eye_r + active_deltas[i] for i in range(mid_idx, mid_idx + window_size)]

    return {
        "schema": "scry.recurrence.v1",
        "kind": "hf_transformer",
        "model_dir": str(mdir),
        "model_type": meta.get("model_type"),
        "num_layers": int(meta["num_layers"]),
        "num_full_attention_layers": len(layers),
        "d_model": d_model,
        "subspace_rank": int(q_basis.shape[1]),
        "window_size": int(window_size),
        "fold_norms": bool(fold_norms),
        "mlp_stein_included": bool(mlp_used),
        "audit_scope": "zero_data_static_projected_operators",
        "approximations": (
            "Level 1 static OV (alpha=1/H) + Level 3 Gaussian-Stein expected SwiGLU Jacobian; "
            "omits data-dependent attention weights and input-conditioned gating."
        ),
        "windows_ov_only": win_ov,
        "windows_ov_plus_stein_mlp": win_full,
        "middle_window_schedule_audit": {
            "physical_window": [int(layers[mid_idx]), int(layers[mid_idx + window_size - 1])],
            "operator_kind": "ov_plus_stein_mlp" if mlp_used else "ov_only",
            "noncommutative_core": analyze_noncommutative_core(mid_ops),
            "anchored": analyze_schedule_geometry(mid_ops, scheds, mode="anchored", eta=eta_eval, readout_basis=r_out),
            "unanchored": analyze_schedule_geometry(mid_ops, scheds, mode="unanchored", readout_basis=r_out),
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }


def scan_checkpoint_recurrence(
    model_dir: Path,
    *,
    window_size: int = 4,
    subspace_rank: int = 64,
    include_mlp: bool = True,
    fold_norms: bool = True,
    eta_eval: float = 0.25,
) -> dict[str, Any]:
    """Auto-dispatch zero-data recurrence scan for Loom looped checkpoints or standard HF models."""
    p = Path(model_dir).expanduser()
    if p.is_file() or _is_loom_vresloop_dir(p):
        from .loom_recurrence_scan import scan_loom_recurrence
        return scan_loom_recurrence(
            p, subspace_rank=subspace_rank, include_mlp=include_mlp, fold_norms=fold_norms, eta_eval=eta_eval,
        )
    return scan_hf_recurrence(
        p, window_size=window_size, subspace_rank=subspace_rank, include_mlp=include_mlp, fold_norms=fold_norms, eta_eval=eta_eval,
    )
