# Depends on: __future__, json, math, typing, numpy.
# Provides: Pure-FP64 zero-prompt Weight Mind-Reading (`decode_vocab_from_tokenizer_json`, `effective_rms_gain`, `top_left_svd`, `decode_residual_axes_vocab`, `analyze_vocab_shift_full`, `summarize_script_mix`) projecting Marchenko-Pastur `dW` write axes and `dW_U` shifts directly into vocabulary space with zero forward passes.
"""Zero-prompt Weight Mind-Reading: decode post-training concepts directly from `dW -> W_U`."""

from __future__ import annotations

import json
import math
from typing import Any, Mapping, Sequence

import numpy as np


def _gpt2_unicode_to_byte() -> dict[str, int]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_GPT2_U2B: dict[str, int] = _gpt2_unicode_to_byte()


def _clean_bpe_token(tok: str) -> str:
    """Decode GPT-2/Qwen byte-level BPE glyphs cleanly into readable UTF-8 (handles CJK & punctuation)."""
    if (tok.startswith("<") and tok.endswith(">")) or (tok.startswith("[") and tok.endswith("]")):
        return tok
    if all(ch in _GPT2_U2B for ch in tok):
        try:
            s = bytes(_GPT2_U2B[ch] for ch in tok).decode("utf-8")
            return s.replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t")
        except UnicodeDecodeError:
            pass
    s = tok.replace("\u0120", " ").replace("\u010a", "\\n").replace("\u2581", " ")
    return s.replace("\r", "\\r").replace("\t", "\\t")


def decode_vocab_from_tokenizer_json(raw_bytes: bytes) -> dict[int, str]:
    """Parse Hugging Face `tokenizer.json` in pure stdlib Python -> `{token_id: readable_str}`."""
    obj = json.loads(raw_bytes.decode("utf-8"))
    id_to_tok: dict[int, str] = {}
    model_vocab = (obj.get("model") or {}).get("vocab")
    if isinstance(model_vocab, dict):
        for tok, tid in model_vocab.items():
            id_to_tok[int(tid)] = _clean_bpe_token(str(tok))
    elif isinstance(model_vocab, list):
        for tid, item in enumerate(model_vocab):
            tok = item[0] if isinstance(item, list) and item else str(item)
            id_to_tok[int(tid)] = _clean_bpe_token(str(tok))
    for entry in obj.get("added_tokens") or ():
        if isinstance(entry, dict) and "id" in entry and "content" in entry:
            id_to_tok[int(entry["id"])] = _clean_bpe_token(str(entry["content"]))
    return id_to_tok


_ZERO_CENTERED_NORM_TYPES = frozenset({
    "gemma", "gemma2", "gemma3", "gemma3_text", "gemma4", "qwen3_5", "qwen3_5_text", "qwen3_8", "qwen3_8_text",
})


def effective_rms_gain(
    w: np.ndarray | None,
    d_model: int,
    *,
    cfg: Mapping[str, Any] | None = None,
    zero_centered: bool | None = None,
) -> np.ndarray:
    """Resolve standard `w` vs zero-centered `(1 + w)` RMSNorm gain using model config when available."""
    if w is None:
        return np.ones((d_model,), dtype=np.float64)
    arr = np.asarray(w, dtype=np.float64).reshape(-1)
    if arr.size != d_model:
        raise ValueError(f"RMSNorm weight size {arr.size} does not match d_model {d_model}")
    if zero_centered is not None:
        return (1.0 + arr) if zero_centered else arr
    if isinstance(cfg, Mapping):
        tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), Mapping) else {}
        mtypes = {str(cfg.get("model_type", "")).lower(), str(tc.get("model_type", "")).lower()} - {""}
        if mtypes:
            return (1.0 + arr) if (mtypes & _ZERO_CENTERED_NORM_TYPES) else arr
    med = float(np.median(arr))
    return (1.0 + arr) if abs(med) < 0.35 else arr


def top_left_svd(mat: np.ndarray, rank: int = 8, n_iter: int = 3, seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic FP64 randomized top-`rank` left singular vectors `(U [m, r], S [r])`."""
    u, s, _ = top_svd_factors(mat, rank=rank, n_iter=n_iter, seed=seed)
    return u, s


def top_svd_factors(mat: np.ndarray, rank: int = 8, n_iter: int = 3, seed: int = 7) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic FP64 randomized top-`rank` `(U [m, r], S [r], V [n, r])` singular factors."""
    a = np.asarray(mat, dtype=np.float64)
    m, n = a.shape
    r = min(rank, m, n)
    if r == 0:
        return np.zeros((m, 0), dtype=np.float64), np.zeros((0,), dtype=np.float64), np.zeros((n, 0), dtype=np.float64)
    if min(m, n) <= r + 16:
        u, s, vt = np.linalg.svd(a, full_matrices=False)
        return u[:, :r], s[:r], vt[:r, :].T
    rng = np.random.default_rng(seed)
    k = min(min(m, n), r + 16)
    om = rng.standard_normal((n, k))
    y = a @ om
    for _ in range(n_iter):
        q, _ = np.linalg.qr(y)
        y = a @ (a.T @ q)
    q, _ = np.linalg.qr(y)
    ub, s, vt = np.linalg.svd(q.T @ a, full_matrices=False)
    return (q @ ub)[:, :r], s[:r], vt[:r, :].T


def decode_input_trigger_axes_vocab(
    v_cols: np.ndarray,
    sv: np.ndarray,
    we_centered_unit: np.ndarray,
    we_valid_mask: np.ndarray,
    id_to_tok: Mapping[int, str],
    *,
    in_rms_gain: np.ndarray | None = None,
    top_k: int = 12,
    n_axes: int = 3,
) -> list[dict[str, Any]]:
    """Project early-layer `dW` input-read right singular vectors `V` through `W_E` to decode input triggers."""
    d = we_centered_unit.shape[1]
    g = np.ones((d,), dtype=np.float64) if in_rms_gain is None else np.asarray(in_rms_gain, dtype=np.float64)
    # Row-space read vector `v` acts on `g * x`, so effective embedding weight is `g * v`
    return decode_residual_axes_vocab(
        v_cols, sv, we_centered_unit, we_valid_mask, id_to_tok,
        rms_gain=g, top_k=top_k, n_axes=n_axes,
    )


def _classify_token_script(tok: str) -> str:
    s = tok.strip()
    if not s:
        return "space"
    if (s.startswith("<") and s.endswith(">")) or (s.startswith("[") and s.endswith("]")):
        return "special"
    has_cjk = any("\u4e00" <= ch <= "\u9fff" or "\u3000" <= ch <= "\u303f" or "\uff00" <= ch <= "\uffef" for ch in s)
    if has_cjk:
        return "cjk"
    has_math = any(ch in "\\^_{}=<>±×÷∑∫√∞≤≥≠∈∀∃ℕℝℤℚ→↔⊢" for ch in s)
    if has_math:
        return "math_code"
    if all(ord(ch) < 128 for ch in s):
        return "ascii"
    return "other_unicode"


def summarize_script_mix(tokens: Sequence[str]) -> dict[str, int]:
    """Count token script categories (`ascii`, `cjk`, `math_code`, `special`, `other_unicode`)."""
    counts: dict[str, int] = {}
    for t in tokens:
        k = _classify_token_script(t)
        counts[k] = counts.get(k, 0) + 1
    return counts


def prepare_centered_wu(wu: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean-center and row-normalize `W_U` in float32 for fast cosine projection `(V, D)`."""
    w = np.asarray(wu, dtype=np.float32)
    mean_v = np.mean(w, axis=0, keepdims=True)
    wc = w - mean_v
    norms = np.linalg.norm(wc, axis=1, keepdims=True)
    valid = (norms[:, 0] > 1e-6)
    wc = wc / np.maximum(norms, 1e-6)
    return wc, valid


def _pack_axis_scores(
    scores: np.ndarray,
    valid_idx: np.ndarray,
    sv_val: float,
    axis_num: int,
    id_to_tok: Mapping[int, str],
    top_k: int,
) -> dict[str, Any]:
    valid_scores = scores[valid_idx]
    mu = float(np.mean(valid_scores))
    sd = float(np.std(valid_scores))
    k_top = min(int(top_k), int(valid_idx.size))
    if k_top >= valid_idx.size:
        pos_sub = np.argsort(valid_scores)[::-1]
        neg_sub = np.argsort(valid_scores)
    else:
        pos_sub = np.argpartition(valid_scores, -k_top)[-k_top:]
        pos_sub = pos_sub[np.argsort(valid_scores[pos_sub])[::-1]]
        neg_sub = np.argpartition(valid_scores, k_top - 1)[:k_top]
        neg_sub = neg_sub[np.argsort(valid_scores[neg_sub])]
    pos_ids, neg_ids = valid_idx[pos_sub], valid_idx[neg_sub]

    def _z(val: float, sign: float) -> float:
        return round(float(sign * (val - mu) / sd), 2) if sd > 1e-12 else 0.0

    pos_toks = [{"id": int(i), "tok": id_to_tok.get(int(i), f"<{int(i)}>"), "cos": round(float(scores[i]), 4), "z": _z(float(scores[i]), 1.0)} for i in pos_ids]
    neg_toks = [{"id": int(i), "tok": id_to_tok.get(int(i), f"<{int(i)}>"), "cos": round(float(scores[i]), 4), "z": _z(float(scores[i]), -1.0)} for i in neg_ids]
    return {
        "axis": axis_num,
        "sv": round(float(sv_val), 5),
        "pos_max_z": pos_toks[0]["z"] if pos_toks else 0.0,
        "neg_max_z": neg_toks[0]["z"] if neg_toks else 0.0,
        "pos_top": pos_toks,
        "neg_top": neg_toks,
        "pos_scripts": summarize_script_mix([t["tok"] for t in pos_toks]),
        "neg_scripts": summarize_script_mix([t["tok"] for t in neg_toks]),
    }


def decode_residual_axes_vocab(
    u_cols: np.ndarray,
    sv: np.ndarray,
    wu_centered_unit: np.ndarray,
    wu_valid_mask: np.ndarray,
    id_to_tok: Mapping[int, str],
    *,
    rms_gain: np.ndarray | None = None,
    top_k: int = 12,
    n_axes: int = 4,
) -> list[dict[str, Any]]:
    """Project top `dW` residual write axes through centered `W_U` to read `+pole` and `-pole` concepts."""
    sv_arr = np.asarray(sv, dtype=np.float64).reshape(-1)
    valid_idx = np.flatnonzero(wu_valid_mask)
    if top_k <= 0 or n_axes <= 0 or sv_arr.size == 0 or valid_idx.size == 0 or float(sv_arr[0]) <= 1e-12:
        return []
    tol = max(1e-12, 1e-7 * float(sv_arr[0]))
    d = wu_centered_unit.shape[1]
    g = np.ones((d,), dtype=np.float64) if rms_gain is None else np.asarray(rms_gain, dtype=np.float64)
    k = min(int(n_axes), int(u_cols.shape[1]), int(sv_arr.size))
    out: list[dict[str, Any]] = []
    for idx in range(k):
        if float(sv_arr[idx]) <= tol:
            break
        vec = u_cols[:, idx].astype(np.float64) * g
        vn = float(np.linalg.norm(vec))
        if vn <= 1e-12:
            continue
        scores = wu_centered_unit @ (vec / vn).astype(np.float32)
        out.append(_pack_axis_scores(scores, valid_idx, float(sv_arr[idx]), idx + 1, id_to_tok, top_k))
    return out


def chunked_project_axes_vocab(
    u_cols: np.ndarray,
    sv: np.ndarray,
    wu_raw: np.ndarray,
    id_to_tok: Mapping[int, str],
    *,
    rms_gain: np.ndarray | None = None,
    top_k: int = 12,
    n_axes: int = 4,
    chunk_rows: int = 8192,
) -> list[dict[str, Any]]:
    """Memory-bounded block-chunked projection of `u_cols` through centered row-normalized `wu_raw` (no 2 GiB copy)."""
    sv_arr = np.asarray(sv, dtype=np.float64).reshape(-1)
    if top_k <= 0 or n_axes <= 0 or sv_arr.size == 0 or float(sv_arr[0]) <= 1e-12 or wu_raw.ndim != 2 or wu_raw.shape[0] == 0:
        return []
    tol = max(1e-12, 1e-7 * float(sv_arr[0]))
    v_n, d = wu_raw.shape
    g = np.ones((d,), dtype=np.float64) if rms_gain is None else np.asarray(rms_gain, dtype=np.float64)
    k = min(int(n_axes), int(u_cols.shape[1]), int(sv_arr.size))
    vecs, sv_kept = [], []
    for idx in range(k):
        if float(sv_arr[idx]) <= tol:
            break
        vec = u_cols[:, idx].astype(np.float64) * g
        vn = float(np.linalg.norm(vec))
        if vn > 1e-12:
            vecs.append((vec / vn).astype(np.float32))
            sv_kept.append((idx + 1, float(sv_arr[idx])))
    if not vecs:
        return []
    v_mat = np.stack(vecs, axis=1)  # (D, K_eff)
    mean_v = np.zeros((d,), dtype=np.float64)
    step = max(256, int(chunk_rows))
    for s0 in range(0, v_n, step):
        mean_v += np.sum(np.asarray(wu_raw[s0 : s0 + step], dtype=np.float32), axis=0, dtype=np.float64)
    mean_f32 = (mean_v / float(v_n)).astype(np.float32)[None, :]
    scores_all = np.empty((v_n, len(vecs)), dtype=np.float32)
    valid_mask = np.zeros((v_n,), dtype=bool)
    for s0 in range(0, v_n, step):
        s1 = min(v_n, s0 + step)
        blk = np.asarray(wu_raw[s0:s1], dtype=np.float32) - mean_f32
        nrm = np.linalg.norm(blk, axis=1, keepdims=True)
        valid_mask[s0:s1] = nrm[:, 0] > 1e-6
        blk /= np.maximum(nrm, 1e-6)
        scores_all[s0:s1] = blk @ v_mat
    valid_idx = np.flatnonzero(valid_mask)
    if valid_idx.size == 0:
        return []
    return [_pack_axis_scores(scores_all[:, j], valid_idx, sv_v, ax_num, id_to_tok, top_k) for j, (ax_num, sv_v) in enumerate(sv_kept)]


def analyze_vocab_shift_full(
    wu_base: np.ndarray,
    wu_target: np.ndarray,
    id_to_tok: Mapping[int, str],
    *,
    top_k: int = 20,
    chunk_rows: int = 8192,
) -> dict[str, Any]:
    """Memory-bounded full-vocabulary `dW_U` shift decoder: top shifted, boosted, and suppressed tokens."""
    wb = np.asarray(wu_base, dtype=np.float32)
    wt = np.asarray(wu_target, dtype=np.float32)
    if wb.ndim != 2 or wt.ndim != 2 or wb.shape[1] != wt.shape[1]:
        raise ValueError(f"Incompatible W_U shapes {wb.shape} vs {wt.shape}")
    v = min(wb.shape[0], wt.shape[0])
    if v == 0 or top_k <= 0:
        return {"frozen": True, "status": "empty", "rel_frob_pct": 0.0, "top_shifted": [], "top_boosted": [], "top_suppressed": []}
    nb = np.empty((v,), dtype=np.float32)
    nt = np.empty((v,), dtype=np.float32)
    nd = np.empty((v,), dtype=np.float32)
    dw_sq, wb_sq = 0.0, 0.0
    step = max(256, int(chunk_rows))
    for s0 in range(0, v, step):
        s1 = min(v, s0 + step)
        b_blk, t_blk = wb[s0:s1], wt[s0:s1]
        d_blk = t_blk - b_blk
        nb[s0:s1] = np.linalg.norm(b_blk, axis=1)
        nt[s0:s1] = np.linalg.norm(t_blk, axis=1)
        nd[s0:s1] = np.linalg.norm(d_blk, axis=1)
        dw_sq += float(np.sum(d_blk.astype(np.float64) ** 2))
        wb_sq += float(np.sum(b_blk.astype(np.float64) ** 2))
    valid = nb > 1e-4
    if not np.any(valid):
        return {
            "frozen": False, "status": "all_zero_base", "vocab_size": int(v),
            "vocab_size_mismatch": bool(wb.shape[0] != wt.shape[0]),
            "rel_frob_pct": None, "top_shifted": [], "top_boosted": [], "top_suppressed": [],
        }
    rel_frob = math.sqrt(dw_sq) / max(math.sqrt(wb_sq), 1e-12)
    if rel_frob < 1e-6:
        return {
            "frozen": True, "status": "frozen", "vocab_size": int(v),
            "vocab_size_mismatch": bool(wb.shape[0] != wt.shape[0]),
            "rel_frob_pct": round(rel_frob * 100.0, 5), "top_shifted": [], "top_boosted": [], "top_suppressed": [],
        }

    rel_row = np.where(valid, nd / np.maximum(nb, 1e-6), 0.0)
    norm_delta = np.where(valid, (nt - nb) / np.maximum(nb, 1e-6), 0.0)

    def _select_pack(mask: np.ndarray, arr: np.ndarray, largest: bool) -> list[dict[str, Any]]:
        idxs = np.flatnonzero(mask)
        if idxs.size == 0:
            return []
        vals = arr[idxs]
        k_i = min(int(top_k), int(idxs.size))
        if k_i >= idxs.size:
            sub = np.argsort(vals)[::-1] if largest else np.argsort(vals)
        elif largest:
            sub = np.argpartition(vals, -k_i)[-k_i:]
            sub = sub[np.argsort(vals[sub])[::-1]]
        else:
            sub = np.argpartition(vals, k_i - 1)[:k_i]
            sub = sub[np.argsort(vals[sub])]
        return [{"id": int(i), "tok": id_to_tok.get(int(i), f"<{int(i)}>"), "val_pct": round(float(arr[i]) * 100.0, 3)} for i in idxs[sub]]

    top_sh = _select_pack(valid & (rel_row > 0.0), rel_row, largest=True)
    top_bo = _select_pack(valid & (norm_delta > 0.0), norm_delta, largest=True)
    top_su = _select_pack(valid & (norm_delta < 0.0), norm_delta, largest=False)
    return {
        "frozen": False,
        "status": "shifted",
        "vocab_size": int(v),
        "vocab_size_mismatch": bool(wb.shape[0] != wt.shape[0]),
        "rel_frob_pct": round(rel_frob * 100.0, 4),
        "median_row_shift_pct": round(float(np.median(rel_row[valid])) * 100.0, 4),
        "top_shifted": top_sh,
        "top_boosted": top_bo,
        "top_suppressed": top_su,
        "shifted_scripts": summarize_script_mix([x["tok"] for x in top_sh]),
        "boosted_scripts": summarize_script_mix([x["tok"] for x in top_bo]),
    }
