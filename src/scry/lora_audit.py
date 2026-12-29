# Depends on: __future__, argparse, json, math, pathlib, re, sys, typing, numpy, scry.{io_safetensors,remote_fetch}.
# Provides: Pure-FP64 zero-data O(r^2 d) LoRA merge auditor (`lora_inner_product`, `lora_principal_angles`, `lora_regulator_matrix`, `lora_commutator_norm`, `lora_conflict_free_merge`, `load_lora_adapter`, `audit_adapter_paths`, CLI).
"""Zero-data O(r^2 d) LoRA interference, Regulator, commutator, and conflict-free merge auditor."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Sequence

import numpy as np

from .io_safetensors import _read_header
from .remote_fetch import decode_tensor_bytes


def _unpack_lora(item: Any) -> tuple[np.ndarray, np.ndarray, float]:
    if isinstance(item, dict):
        a, b, sc = item["A"], item["B"], float(item.get("scale", 1.0))
    else:
        a, b, sc = item[0], item[1], (float(item[2]) if len(item) > 2 else 1.0)
    a64, b64 = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a64.ndim != 2 or b64.ndim != 2 or a64.shape[0] != b64.shape[1]:
        raise ValueError(f"Expected A[r, d_in], B[d_out, r]; got A{a64.shape}, B{b64.shape}")
    return a64, b64, sc


def lora_inner_product(a1: np.ndarray, b1: np.ndarray, a2: np.ndarray, b2: np.ndarray, scale1: float = 1.0, scale2: float = 1.0) -> float:
    """Exact Frobenius inner product <s1*B1@A1, s2*B2@A2>_F = s1*s2*tr((B1^T B2)(A2 A1^T)) in O(r^2 d)."""
    a1, b1, s1 = _unpack_lora((a1, b1, scale1))
    a2, b2, s2 = _unpack_lora((a2, b2, scale2))
    return float(s1 * s2 * np.sum((b1.T @ b2) * (a1 @ a2.T)))


def lora_frobenius_norm(a: np.ndarray, b: np.ndarray, scale: float = 1.0) -> float:
    """Exact ||scale * B @ A||_F in O(r^2 d)."""
    return math.sqrt(max(lora_inner_product(a, b, a, b, scale, scale), 0.0))


def lora_subspace_bases(a: np.ndarray, b: np.ndarray, tol: float = 1e-12) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact thin SVD bases (U_B, s, V_A) of B @ A in O(r^2 d) via reduced QR + r x r SVD."""
    a64, b64, _ = _unpack_lora((a, b, 1.0))
    qb, rb = np.linalg.qr(b64, mode="reduced")
    qa, ra = np.linalg.qr(a64.T, mode="reduced")
    uc, s, vtc = np.linalg.svd(rb @ ra.T, full_matrices=False)
    if s.size == 0 or s[0] <= 1e-30:
        return np.zeros((b64.shape[0], 0)), np.zeros((0,)), np.zeros((a64.shape[1], 0))
    keep = s > tol * s[0]
    return qb @ uc[:, keep], s[keep], qa @ vtc[keep, :].T


def _subspace_cosines(u1: np.ndarray, u2: np.ndarray) -> np.ndarray:
    if u1.shape[1] == 0 or u2.shape[1] == 0:
        return np.zeros((0,), dtype=np.float64)
    return np.clip(np.linalg.svd(u1.T @ u2, compute_uv=False), 0.0, 1.0)


def lora_principal_angles(a1: np.ndarray, b1: np.ndarray, a2: np.ndarray, b2: np.ndarray) -> dict[str, Any]:
    """Exact left (U_B) and right (V_A) subspace principal angles between two LoRAs in O(r^2 d)."""
    u1, _, v1 = lora_subspace_bases(a1, b1)
    u2, _, v2 = lora_subspace_bases(a2, b2)
    cl, cr = _subspace_cosines(u1, u2), _subspace_cosines(v1, v2)
    return {
        "left_cos_max": float(cl[0]) if cl.size else 0.0, "left_cos_mean": float(np.mean(cl)) if cl.size else 0.0,
        "left_angles_deg": [round(float(x), 4) for x in np.degrees(np.arccos(cl))],
        "right_cos_max": float(cr[0]) if cr.size else 0.0, "right_cos_mean": float(np.mean(cr)) if cr.size else 0.0,
        "right_angles_deg": [round(float(x), 4) for x in np.degrees(np.arccos(cr))],
    }


def lora_regulator_matrix(loras: Sequence[Any]) -> dict[str, Any]:
    """Exact m x m normalized Gram matrix G, m-way Regulator det(G)^(1/m), and pairwise principal angles."""
    parsed = [_unpack_lora(x) for x in loras]
    m = len(parsed)
    if m == 0:
        raise ValueError("Need at least one LoRA adapter")
    kf = np.zeros((m, m), dtype=np.float64)
    for i in range(m):
        for j in range(i, m):
            kf[i, j] = kf[j, i] = lora_inner_product(parsed[i][0], parsed[i][1], parsed[j][0], parsed[j][1], parsed[i][2], parsed[j][2])
    norms = np.sqrt(np.maximum(np.diag(kf), 0.0))
    denom = np.outer(norms, norms)
    g = np.where(denom > 1e-30, np.clip(kf / np.maximum(denom, 1e-30), -1.0, 1.0), 0.0)
    ev = np.linalg.eigvalsh(0.5 * (g + g.T))
    regulator = float(math.exp(float(np.mean(np.log(ev))))) if np.all(ev > 1e-15) else 0.0

    bases = [lora_subspace_bases(a, b) for a, b, _ in parsed]
    pairs: list[dict[str, Any]] = []
    for i in range(m):
        for j in range(i + 1, m):
            cl, cr = _subspace_cosines(bases[i][0], bases[j][0]), _subspace_cosines(bases[i][2], bases[j][2])
            pairs.append({
                "pair": [i, j], "frob_cos": float(g[i, j]),
                "left_cos_max": float(cl[0]) if cl.size else 0.0, "left_cos_mean": float(np.mean(cl)) if cl.size else 0.0,
                "right_cos_max": float(cr[0]) if cr.size else 0.0, "right_cos_mean": float(np.mean(cr)) if cr.size else 0.0,
            })
    off = [p["frob_cos"] for p in pairs]
    return {
        "n_adapters": m, "norms": [float(x) for x in norms], "gram_frob": kf, "gram_norm": g, "regulator": regulator,
        "min_pair_cos": min(off) if off else 1.0, "max_abs_pair_cos": max((abs(x) for x in off), default=0.0), "pairwise": pairs,
    }


def lora_commutator_norm(a1: np.ndarray, b1: np.ndarray, a2: np.ndarray, b2: np.ndarray, scale1: float = 1.0, scale2: float = 1.0) -> float:
    """Exact ||[dW1, dW2]||_F for square projections (d_in == d_out) purely in O(r^2 d) via trace identities."""
    a1, b1, s1 = _unpack_lora((a1, b1, scale1))
    a2, b2, s2 = _unpack_lora((a2, b2, scale2))
    if b1.shape[0] != a1.shape[1] or b2.shape[0] != a2.shape[1] or b1.shape[0] != b2.shape[0]:
        raise ValueError(f"Commutator requires matching square shapes; got {(b1.shape[0], a1.shape[1])} vs {(b2.shape[0], a2.shape[1])}")
    c = s1 * s2
    if c == 0.0:
        return 0.0
    p12, p21 = a1 @ b2, a2 @ b1
    t_xy = float(np.sum(((b1.T @ b1) @ p12) * (p12 @ (a2 @ a2.T))))
    t_yx = float(np.sum(((b2.T @ b2) @ p21) * (p21 @ (a1 @ a1.T))))
    t_cr = float(np.sum((p12.T @ (b1.T @ b2)) * ((a1 @ a2.T).T @ p21.T)))
    sq, scale_ref = t_xy + t_yx - 2.0 * t_cr, t_xy + t_yx
    if scale_ref <= 1e-30:
        return 0.0
    if sq > 1e-10 * scale_ref:
        return abs(c) * math.sqrt(max(sq, 0.0))
    r1 = b1.shape[1]
    _, rb = np.linalg.qr(np.concatenate([b1, b2], axis=1), mode="reduced")
    _, ra = np.linalg.qr(np.concatenate([a1.T, a2.T], axis=1), mode="reduced")
    return abs(c) * float(np.linalg.norm(rb[:, :r1] @ p12 @ ra[:, r1:].T - rb[:, r1:] @ p21 @ ra[:, :r1].T))


def lora_conflict_free_merge(
    loras: Sequence[Any], mode: str = "gram_schmidt", weights: Sequence[float] | None = None, tol: float = 1e-12
) -> dict[str, Any]:
    """O(R^2 d) orthogonalized/conflict-free merge returning low-rank (A_merged, B_merged) + diagnostics."""
    if mode not in ("gram_schmidt", "subspace_prune"):
        raise ValueError(f"Unsupported merge mode: {mode}")
    parsed = [_unpack_lora(x) for x in loras]
    m = len(parsed)
    if m == 0:
        raise ValueError("Need at least one LoRA adapter")
    w_vec = [1.0] * m if weights is None else [float(w) for w in weights]
    if len(w_vec) != m:
        raise ValueError("weights length must match loras")

    reg_info = lora_regulator_matrix([(a, b, sc * w) for (a, b, sc), w in zip(parsed, w_vec)])
    d_out, d_in = parsed[0][1].shape[0], parsed[0][0].shape[1]
    if any(b.shape[0] != d_out or a.shape[1] != d_in for a, b, _ in parsed):
        raise ValueError("All LoRA adapters must share (d_out, d_in)")

    qb, rb = np.linalg.qr(np.concatenate([b for _, b, _ in parsed], axis=1), mode="reduced")
    qa, ra = np.linalg.qr(np.concatenate([a.T for a, _, _ in parsed], axis=1), mode="reduced")
    cores, pos = [], 0
    for (a, _, sc), w in zip(parsed, w_vec):
        r = a.shape[0]
        cores.append((sc * w) * (rb[:, pos:pos + r] @ ra[:, pos:pos + r].T))
        pos += r

    c_norms_sq = [float(np.sum(c * c)) for c in cores]
    naive_sum_norm = float(np.linalg.norm(np.sum(cores, axis=0)))
    orth_ideal_sq = float(sum(c_norms_sq))

    if mode == "gram_schmidt":
        basis, kept_cores, retained = [], [], []
        for c, nsq in zip(cores, c_norms_sq):
            e = c.copy()
            for u in basis:
                e -= float(np.sum(e * u)) * u
            ensq = float(np.sum(e * e))
            retained.append((ensq / nsq) if nsq > 1e-30 else 0.0)
            kept_cores.append(e)
            if ensq > (tol ** 2) * max(nsq, 1e-30):
                basis.append(e / math.sqrt(ensq))
        c_merged = np.sum(kept_cores, axis=0)
    else:
        modes: list[tuple[float, int, np.ndarray]] = []
        for i, c in enumerate(cores):
            ui, si, vti = np.linalg.svd(c, full_matrices=False)
            s0 = float(si[0]) if si.size else 0.0
            for k_idx, sval in enumerate(si):
                if sval > tol * s0:
                    modes.append((float(sval), i, np.outer(ui[:, k_idx], vti[k_idx, :])))
        modes.sort(key=lambda t: (-t[0], t[1]))
        c_acc, kept_e = np.zeros_like(cores[0]), [0.0] * m
        for sval, i, mode_mat in modes:
            acc_norm = float(np.linalg.norm(c_acc))
            if acc_norm > 1e-30 and float(np.sum(mode_mat * c_acc)) < -1e-12 * acc_norm:
                continue
            c_acc = c_acc + sval * mode_mat
            kept_e[i] += sval * sval
        retained = [(kept_e[i] / c_norms_sq[i]) if c_norms_sq[i] > 1e-30 else 0.0 for i in range(m)]
        c_merged = c_acc

    um, sm, vtm = np.linalg.svd(c_merged, full_matrices=False)
    if sm.size and sm[0] > 1e-30:
        keep = sm > tol * sm[0]
        sq = np.sqrt(sm[keep])
        b_merged, a_merged = (qb @ um[:, keep]) * sq[None, :], sq[:, None] * (vtm[keep, :] @ qa.T)
    else:
        b_merged, a_merged = np.zeros((d_out, 0), dtype=np.float64), np.zeros((0, d_in), dtype=np.float64)

    merged_norm = float(np.linalg.norm(c_merged))
    align = [float(np.sum(c_merged * c) / (merged_norm * math.sqrt(nsq))) if (merged_norm > 1e-30 and nsq > 1e-30) else 0.0 for c, nsq in zip(cores, c_norms_sq)]
    cancel_ratio = 1.0 - (naive_sum_norm ** 2 / orth_ideal_sq) if orth_ideal_sq > 1e-30 else 0.0
    return {
        "mode": mode, "A_merged": a_merged, "B_merged": b_merged, "rank": int(a_merged.shape[0]),
        "retained_energy": [round(float(x), 6) for x in retained], "merged_alignment_cos": [round(float(x), 6) for x in align],
        "naive_sum_norm": naive_sum_norm, "merged_norm": merged_norm, "orthogonal_ideal_norm": math.sqrt(max(orth_ideal_sq, 0.0)),
        "diagnostics": {
            "regulator_before": reg_info["regulator"], "destructive_cancellation_ratio": round(float(cancel_ratio), 6),
            "colliding_pairs": [p for p in reg_info["pairwise"] if p["frob_cos"] < -0.1 or abs(p["frob_cos"]) > 0.3],
        },
    }


def _canonical_module_name(key: str) -> tuple[str, str] | None:
    m = re.match(r"^(?:base_model\.model\.)?(.*?)\.(lora_[ABab])(?:\.[^.]+)?(?:\.weight)?$", key)
    return (m.group(1), "A" if m.group(2).endswith(("A", "a")) else "B") if m else None


def _canonical_ab_layout(a_raw: np.ndarray, b_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a, b = np.asarray(a_raw, dtype=np.float64), np.asarray(b_raw, dtype=np.float64)
    if a.shape[0] == b.shape[1] and a.shape[0] <= a.shape[1] and b.shape[1] <= b.shape[0]:
        return a, b
    if a.shape[1] == b.shape[0] and a.shape[1] <= a.shape[0] and b.shape[0] <= b.shape[1]:
        return a.T, b.T
    if a.shape[0] == b.shape[1]:
        return a, b
    if a.shape[1] == b.shape[0]:
        return a.T, b.T
    raise ValueError(f"Incompatible LoRA factor shapes A{a.shape}, B{b.shape}")


def _load_safetensors_f32(path: Path) -> dict[str, np.ndarray]:
    """Read BF16, F16, or F32 safetensors file strictly on CPU without torch/mlx."""
    hdr, data_start = _read_header(path)
    out: dict[str, np.ndarray] = {}
    with path.open("rb") as fh:
        for k, meta in hdr.items():
            if k == "__metadata__":
                continue
            s0, s1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
            fh.seek(data_start + s0)
            out[k] = decode_tensor_bytes(fh.read(s1 - s0), str(meta["dtype"]), tuple(int(x) for x in meta["shape"]))
    return out


def load_lora_adapter(path: str | Path) -> tuple[dict[str, tuple[np.ndarray, np.ndarray, float]], dict[str, Any]]:
    """Load local PEFT or MLX .safetensors (BF16/F16/F32) LoRA adapter into canonical (A, B, scale) map."""
    p = Path(path)
    cfg_path = (p / "adapter_config.json") if p.is_dir() else (p.parent / "adapter_config.json")
    scale, cfg = 1.0, {}
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text())
        if "lora_alpha" in cfg and "r" in cfg and float(cfg["r"]) > 0:
            scale = float(cfg["lora_alpha"]) / float(cfg["r"])
        elif isinstance(cfg.get("lora_parameters"), dict) and "scale" in cfg["lora_parameters"]:
            scale = float(cfg["lora_parameters"]["scale"])
        elif "scale" in cfg:
            scale = float(cfg["scale"])

    st_files = sorted(p.glob("*.safetensors")) if p.is_dir() else [p]
    if not st_files:
        raise FileNotFoundError(f"No .safetensors files in {p}")
    raw_pairs: dict[str, dict[str, np.ndarray]] = {}
    fmt = "unknown"
    for sf in st_files:
        for k, arr in _load_safetensors_f32(sf).items():
            parsed = _canonical_module_name(k)
            if parsed is not None:
                fmt = "peft" if (".lora_A" in k or ".lora_B" in k) else "mlx"
                raw_pairs.setdefault(parsed[0], {})[parsed[1]] = arr
    modules = {mod: (*_canonical_ab_layout(pr["A"], pr["B"]), scale) for mod, pr in raw_pairs.items() if "A" in pr and "B" in pr}
    return modules, {"path": str(p), "format": fmt, "scale": scale, "n_modules": len(modules), "config": cfg}


def audit_adapter_paths(paths: Sequence[str | Path], mode: str = "gram_schmidt") -> dict[str, Any]:
    """Audit 2+ local .safetensors LoRA adapters across all shared modules in O(r^2 d)."""
    if len(paths) < 2:
        raise ValueError("Provide at least 2 LoRA adapters to audit")
    loaded = [load_lora_adapter(p) for p in paths]
    maps, metas = [x[0] for x in loaded], [x[1] for x in loaded]
    shared = sorted(set.intersection(*(set(mp.keys()) for mp in maps)))
    if not shared:
        raise ValueError("No shared LoRA module keys across adapters")

    m = len(paths)
    per_mod: dict[str, Any] = {}
    gram_accum, retained_accum = np.zeros((m, m), dtype=np.float64), np.zeros(m, dtype=np.float64)
    regs, comms = [], []
    for mod in shared:
        loras = [mp[mod] for mp in maps]
        reg, mrg = lora_regulator_matrix(loras), lora_conflict_free_merge(loras, mode=mode)
        gram_accum += reg["gram_norm"]
        regs.append(reg["regulator"])
        retained_accum += np.asarray(mrg["retained_energy"], dtype=np.float64)
        comm_pairs = []
        if loras[0][1].shape[0] == loras[0][0].shape[1]:
            for i in range(m):
                for j in range(i + 1, m):
                    cn = lora_commutator_norm(loras[i][0], loras[i][1], loras[j][0], loras[j][1], loras[i][2], loras[j][2])
                    comm_pairs.append({"pair": [i, j], "commutator_norm": round(cn, 6)})
                    comms.append(cn)
        per_mod[mod] = {
            "regulator": round(reg["regulator"], 6), "min_pair_cos": round(reg["min_pair_cos"], 6),
            "max_abs_pair_cos": round(reg["max_abs_pair_cos"], 6), "retained_energy": mrg["retained_energy"],
            "destructive_cancellation_ratio": mrg["diagnostics"]["destructive_cancellation_ratio"], "commutators": comm_pairs,
        }

    mean_gram, mean_reg, min_reg = gram_accum / len(shared), float(np.mean(regs)), float(np.min(regs))
    mean_ret = (retained_accum / len(shared)).tolist()
    min_cos = min((float(mean_gram[i, j]) for i in range(m) for j in range(i + 1, m)), default=1.0)
    linear_ok = mean_reg >= 0.90 and min_cos > -0.05
    return {
        "adapters": metas, "n_shared_modules": len(shared),
        "summary": {
            "mean_regulator": round(mean_reg, 6), "min_regulator": round(min_reg, 6),
            "mean_collision_heatmap": [[round(float(v), 5) for v in row] for row in mean_gram],
            "mean_commutator_norm": round(float(np.mean(comms)), 6) if comms else None,
            "max_commutator_norm": round(float(np.max(comms)), 6) if comms else None,
            "recommended_strategy": "linear_sum" if linear_ok else mode,
            "recommended_weights": [1.0] * m if linear_ok else [round(max(0.25, r), 4) for r in mean_ret],
        },
        "modules": per_mod,
    }


def main(argv: Sequence[str] | None = None) -> int:
    from . import __version__

    ap = argparse.ArgumentParser(description="Zero-data O(r^2 d) LoRA merge auditor for local .safetensors adapters.")
    ap.add_argument("--version", action="version", version=f"scry-lora {__version__}")
    ap.add_argument("adapters", nargs="+", help="Paths to 2+ local LoRA adapter directories or .safetensors files")
    ap.add_argument("--mode", choices=("gram_schmidt", "subspace_prune"), default="gram_schmidt")
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args(argv)
    try:
        rep = audit_adapter_paths(args.adapters, mode=args.mode)
    except (ValueError, FileNotFoundError) as exc:
        print(f"scry-lora error: {exc}", file=sys.stderr)
        return 1
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(rep, indent=2) + "\n")
    s = rep["summary"]
    print(f"Audited {len(rep['adapters'])} adapters across {rep['n_shared_modules']} shared modules | Regulator mean={s['mean_regulator']:.4f} min={s['min_regulator']:.4f} | Commutator mean={s['mean_commutator_norm']} | Strategy={s['recommended_strategy']} weights={s['recommended_weights']}")
    for row in s["mean_collision_heatmap"]:
        print("  ", row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
