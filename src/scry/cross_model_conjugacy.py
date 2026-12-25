# Depends on: typing, numpy, scipy.cluster.hierarchy, scipy.spatial.distance, conjugacy_math.py.
# Provides: shared-U simultaneous (QK, OV) conjugacy, operator geometry metrics, spectrum-matched Haar nulls, and exact average-linkage clustering.
"""Cross-model orthogonal conjugacy: shared-U (QK, OV), geometry invariants, Haar nulls, and UPGMA clustering."""

from __future__ import annotations

from typing import Sequence
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from .conjugacy_math import compact_endomorphism, operator_singular_values

_ZERO_GEOM = dict(ov_spec_conc=0.0, sym_frac=0.0, skew_frac=0.0, ov_sign_strength=0.0, rel_nonnormality=0.0)


def _geom_from_parts(svals: np.ndarray, tr_t: float, tr_t2: float, eigs: np.ndarray) -> dict[str, float]:
    frob2 = float(np.dot(svals, svals))
    if frob2 <= 1e-30:
        return dict(_ZERO_GEOM)
    sym_f = float(np.clip(0.5 * (frob2 + tr_t2) / frob2, 0.0, 1.0))
    eig_e, nuc = float(np.sum(eigs.real ** 2 + eigs.imag ** 2)), float(np.sum(svals))
    return dict(ov_spec_conc=float(svals[0] ** 2 / frob2), sym_frac=sym_f, skew_frac=float(1.0 - sym_f),
                ov_sign_strength=float(np.clip(tr_t / nuc, -1.0, 1.0)) if nuc > 1e-30 else 0.0,
                rel_nonnormality=float(np.sqrt(max(0.0, frob2 - eig_e) / frob2)))

def core_geometry_metrics(mat: np.ndarray) -> dict[str, float]:
    """Exact spectral concentration, sym/skew split, sign strength, and non-normality for a square operator."""
    t = np.asarray(mat, dtype=np.float64)
    if t.ndim != 2 or t.shape[0] != t.shape[1]:
        raise ValueError(f"Expected square 2D matrix, got {t.shape}")
    return _geom_from_parts(np.linalg.svd(t, compute_uv=False), float(np.trace(t)),
                            float(np.sum(t * t.T)), np.linalg.eigvals(t))

def factor_geometry_metrics(left: np.ndarray, right: np.ndarray) -> dict[str, float]:
    """Exact untruncated geometry invariants of T = left.T @ right via d_h x d_h identities (no D x D build)."""
    a, b = np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2 or a.shape != b.shape:
        raise ValueError(f"Incompatible factor shapes {a.shape} vs {b.shape}")
    svals = operator_singular_values(a, b)
    if float(np.dot(svals, svals)) <= max(1e-30, 1e-28 * float(np.sum(a * a)) * float(np.sum(b * b))):
        return dict(_ZERO_GEOM)
    m = b @ a.T
    return _geom_from_parts(svals, float(np.trace(m)), float(np.sum(m * m.T)), np.linalg.eigvals(m))

def _zero_core() -> dict:
    z1, z11 = np.zeros(1), np.zeros((1, 1))
    return dict(core=z11, frob=0.0, svals=z1, u_left=np.eye(1), sym_eigs=z1, sym_vecs=np.eye(1),
                skew_in_sym=z11, skew_svals=z1, pos_eigs=z1, neg_eigs=z1, core_sym_frac=0.0, core_skew_frac=0.0, rank=0)

def core_from_matrix(mat: np.ndarray, *, frob: float | None = None) -> dict:
    """Build a unit-norm conjugacy core dict with spectral caches from any square matrix."""
    arr = np.asarray(mat, dtype=np.float64)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-30:
        return _zero_core()
    u = arr / norm
    sym, skew = 0.5 * (u + u.T), 0.5 * (u - u.T)
    se, sv = np.linalg.eigh(sym)
    se, sv = se[::-1], sv[:, ::-1]
    u_left, svals, _ = np.linalg.svd(u, full_matrices=False)
    csym = float(np.clip(np.sum(sym * sym), 0.0, 1.0))
    return dict(core=u, frob=norm if frob is None else float(frob), svals=svals, u_left=u_left,
                sym_eigs=se, sym_vecs=sv, skew_in_sym=sv.T @ skew @ sv, skew_svals=np.linalg.svd(skew, compute_uv=False),
                pos_eigs=np.sort(se[se > 0.0])[::-1], neg_eigs=np.sort(-se[se < 0.0])[::-1],
                core_sym_frac=csym, core_skew_frac=float(1.0 - csym), rank=int(u.shape[0]))

def build_standalone_core(left: np.ndarray, right: np.ndarray, *, max_rank: int = 32) -> dict:
    """Build enriched compact_endomorphism core with pos/neg symmetric spectra and core sym/skew shares."""
    c = compact_endomorphism(left, right, max_rank=max_rank)
    if c["frob"] <= 0.0:
        return _zero_core()
    se = c["sym_eigs"]
    csym = float(np.clip(np.dot(se, se), 0.0, 1.0))
    c.update(pos_eigs=np.sort(se[se > 0.0])[::-1], neg_eigs=np.sort(-se[se < 0.0])[::-1],
             core_sym_frac=csym, core_skew_frac=float(1.0 - csym))
    return c


def build_simultaneous_core(q_h, k_g, o_h, v_g, *, max_rank: int = 32) -> dict:
    """Compress (QK, OV) into ONE shared orthonormal subspace U_span (rank <= max_rank), gauge-invariant."""
    q, k, o, v = (np.asarray(x, dtype=np.float64) for x in (q_h, k_g, o_h, v_g))
    if not (q.ndim == 2 and q.shape == k.shape == o.shape == v.shape):
        raise ValueError(f"Expected 4 matching 2D factors, got {q.shape}, {k.shape}, {o.shape}, {v.shape}")
    h = q.shape[0]
    _, rm = np.linalg.qr(np.hstack((q.T, k.T, o.T, v.T)), mode="reduced")
    rq, rk, ro, rv = rm[:, :h], rm[:, h : 2 * h], rm[:, 2 * h : 3 * h], rm[:, 3 * h :]
    cq, co = rq @ rk.T, ro @ rv.T
    fq, fo = float(np.linalg.norm(cq)), float(np.linalg.norm(co))
    z_out = dict(qk=_zero_core(), ov=_zero_core(), rank=0, qk_retained=0.0, ov_retained=0.0)
    if (fq <= 1e-14 * max(float(np.linalg.norm(rq)) * float(np.linalg.norm(rk)), 1e-30)
            or fo <= 1e-14 * max(float(np.linalg.norm(ro)) * float(np.linalg.norm(rv)), 1e-30)):
        return z_out
    mq, mo = cq / fq, co / fo
    evals, evecs = np.linalg.eigh(mq @ mq.T + mq.T @ mq + mo @ mo.T + mo.T @ mo)
    keep = np.flatnonzero(evals > 1e-14 * max(float(evals[-1]), 1e-30))
    if keep.size == 0:
        return z_out
    u_top = evecs[:, keep[-max_rank:]]
    tq, to = u_top.T @ mq @ u_top, u_top.T @ mo @ u_top
    qr, or_ = float(np.clip(np.sum(tq * tq), 0.0, 1.0)), float(np.clip(np.sum(to * to), 0.0, 1.0))
    return dict(qk=core_from_matrix(tq, frob=fq * np.sqrt(qr)), ov=core_from_matrix(to, frob=fo * np.sqrt(or_)),
                rank=int(u_top.shape[1]), qk_retained=qr, ov_retained=or_)


def pack_cores_for_batch(cores: Sequence[dict], rank: int | None = None) -> dict[str, np.ndarray]:
    """Pack core dicts into uniform-rank FP64 arrays for vectorized upper bounds and batched Cayley ascent."""
    n = len(cores)
    r = max(max((int(c["rank"]) for c in cores), default=1) if rank is None else int(rank), 1)
    m, e, k, u = (np.zeros((n, r, r), dtype=np.float64) for _ in range(4))
    pos, neg, sk, sv = (np.zeros((n, r), dtype=np.float64) for _ in range(4))
    sym_f, skew_f, valid = np.zeros(n), np.zeros(n), np.zeros(n, dtype=bool)
    for i, c in enumerate(cores):
        if c["frob"] <= 0.0 or c["rank"] <= 0:
            e[i] = u[i] = np.eye(r)
            continue
        valid[i], ri = True, int(c["rank"])
        m[i, :ri, :ri] = c["core"]
        if ri == r:
            e[i], k[i], u[i] = c["sym_vecs"], c["skew_in_sym"], c["u_left"]
        else:
            ev = np.linalg.eigh(0.5 * (m[i] + m[i].T))[1][:, ::-1]
            e[i], k[i], u[i] = ev, ev.T @ (0.5 * (m[i] - m[i].T)) @ ev, np.linalg.svd(m[i], full_matrices=False)[0]
        for dst, src in ((pos, c["pos_eigs"]), (neg, c["neg_eigs"]), (sk, c["skew_svals"]), (sv, c["svals"])):
            dst[i, : src.size] = src
        sym_f[i], skew_f[i] = c["core_sym_frac"], c["core_skew_frac"]
    return dict(M=m, E=e, K=k, U=u, pos=pos, neg=neg, skew_s=sk, svals=sv, sym_f=sym_f, skew_f=skew_f, valid=valid, rank=r)


def pack_shared_basis(pq: dict[str, np.ndarray], po: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Covariant full-rank joint eigenbasis E_joint and projected (Cq, Co) eliminating single-operator nullspaces."""
    mq, mo = pq["M"], po["M"]
    mqt, mot = np.swapaxes(mq, -1, -2), np.swapaxes(mo, -1, -2)
    h_j = 0.5 * (mq + mqt) + 0.685 * (mo + mot) + 0.73 * (mq @ mqt + mqt @ mq) + 1.19 * (mo @ mot + mot @ mo)
    ej = np.linalg.eigh(h_j)[1][:, :, ::-1]
    ejt = np.swapaxes(ej, -1, -2)
    return ej, ejt @ mq @ ej, ejt @ mo @ ej


def ov_upper_bound_matrix(packed: dict[str, np.ndarray]) -> np.ndarray:
    """Exact N x N upper bound combining spectral sym/skew splitting, sym/skew Cauchy-Schwarz, and bilateral SVD."""
    ub_s = packed["pos"] @ packed["pos"].T + packed["neg"] @ packed["neg"].T + packed["skew_s"] @ packed["skew_s"].T
    ss, sk = np.sqrt(np.maximum(0.0, packed["sym_f"])), np.sqrt(np.maximum(0.0, packed["skew_f"]))
    ub = np.minimum(np.minimum(ub_s, np.outer(ss, ss) + np.outer(sk, sk)), packed["svals"] @ packed["svals"].T)
    ub = np.where(np.outer(packed["valid"], packed["valid"]), np.clip(ub, -1.0, 1.0), 0.0)
    np.fill_diagonal(ub, np.where(packed["valid"], 1.0, 0.0))
    return ub

def shared_joint_upper_bound_matrix(pq: dict[str, np.ndarray], po: dict[str, np.ndarray]) -> np.ndarray:
    """Exact N x N upper bound for shared-U simultaneous min(sim_qk, sim_ov)."""
    return np.minimum(ov_upper_bound_matrix(pq), ov_upper_bound_matrix(po))

def _sign_sync_starts(e1: np.ndarray, e2: np.ndarray, sync: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    svecs = np.linalg.eigh(0.5 * (sync + np.swapaxes(sync, -1, -2)))[1]
    signs = np.where(svecs[:, :, -1] >= 0.0, 1.0, -1.0)
    e1t, sf = np.swapaxes(e1, -1, -2), signs.copy()
    sf[:, -1] *= -1.0
    return (e2 * signs[:, None, :]) @ e1t, (e2 * sf[:, None, :]) @ e1t, e2 @ e1t

def _cayley_step(va: np.ndarray, grad: np.ndarray, step: np.ndarray, eye: np.ndarray) -> np.ndarray:
    gv = grad @ np.swapaxes(va, -1, -2)
    half = (0.5 * step)[:, None, None] * (gv - np.swapaxes(gv, -1, -2))
    return np.linalg.solve(eye - half, va + half @ va)


def _cayley_batch_ov(m1, m2, e1, e2, k1, k2, u1, u2, *, max_iter: int = 15, tol: float = 1e-6) -> np.ndarray:
    """Batched monotone Cayley-retraction ascent on O(r) for <V M1 V^T, M2>."""
    b, r, _ = m1.shape
    if b == 0:
        return np.zeros(0, dtype=np.float64)
    starts = (*_sign_sync_starts(e1, e2, k1 * k2), u2 @ np.swapaxes(u1, -1, -2))
    v, sc = starts[0], np.sum((starts[0] @ m1) * (m2 @ starts[0]), axis=(-1, -2))
    for c in starts[1:]:
        cs = np.sum((c @ m1) * (m2 @ c), axis=(-1, -2))
        pk = cs > sc
        v, sc = np.where(pk[:, None, None], c, v), np.where(pk, cs, sc)
    m1t, m2t, eye, step, act = np.swapaxes(m1, -1, -2), np.swapaxes(m2, -1, -2), np.eye(r)[None], np.full(b, 1.5), np.arange(b)
    for _ in range(max_iter):
        if act.size == 0:
            break
        va = v[act]
        vn = _cayley_step(va, m2[act] @ va @ m1t[act] + m2t[act] @ va @ m1[act], step[act], eye)
        sn = np.sum((vn @ m1[act]) * (m2[act] @ vn), axis=(-1, -2))
        d = sn - sc[act]
        bt = d > 1e-12
        v[act], sc[act] = np.where(bt[:, None, None], vn, va), np.where(bt, sn, sc[act])
        step[act] = np.where(bt, np.minimum(4.0, step[act] * 1.3), step[act] * 0.4)
        act = act[(~bt & (step[act] > 1e-4)) | (bt & (d > tol))]
    return np.clip(sc, -1.0, 1.0)


def _cayley_batch_shared(
    aq, ao, bq, bo, ej1, ej2, cq1, cq2, co1, co2, eo1, eo2, ko1, ko2, *, max_iter: int = 20, tol: float = 1e-6
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Batched shared-U Cayley ascent maximizing simultaneous min(s_qk(U), s_ov(U))."""
    b, r, _ = aq.shape
    if b == 0:
        z = np.zeros(0, dtype=np.float64)
        return z, z, z
    starts = (*_sign_sync_starts(ej1, ej2, cq1 * cq2 + co1 * co2), _sign_sync_starts(eo1, eo2, ko1 * ko2)[0])
    u = starts[0]
    sq, so = np.sum((u @ aq) * (bq @ u), axis=(-1, -2)), np.sum((u @ ao) * (bo @ u), axis=(-1, -2))
    bjt, bsum = np.minimum(sq, so), sq + so
    for c in starts[1:]:
        cq, co = np.sum((c @ aq) * (bq @ c), axis=(-1, -2)), np.sum((c @ ao) * (bo @ c), axis=(-1, -2))
        cm, cs = np.minimum(cq, co), cq + co
        pk = (cm > bjt + 1e-9) | ((np.abs(cm - bjt) <= 1e-9) & (cs > bsum))
        u, sq, so, bjt, bsum = np.where(pk[:, None, None], c, u), np.where(pk, cq, sq), np.where(pk, co, so), np.where(pk, cm, bjt), np.where(pk, cs, bsum)
    aqt, bqt, aot, bot = (np.swapaxes(x, -1, -2) for x in (aq, bq, ao, bo))
    eye, step, p1 = np.eye(r)[None], np.full(b, 1.5), max(1, (2 * max_iter) // 3)
    bsq, bso, csq, cso, act = sq.copy(), so.copy(), sq.copy(), so.copy(), np.arange(b)
    for it in range(max_iter):
        if act.size == 0:
            break
        ua = u[act]
        gq, go = bq[act] @ ua @ aqt[act] + bqt[act] @ ua @ aq[act], bo[act] @ ua @ aot[act] + bot[act] @ ua @ ao[act]
        wq = np.full(act.size, 0.5) if it < p1 else np.where(csq[act] < cso[act], 0.8, 0.2)
        un = _cayley_step(ua, wq[:, None, None] * gq + (1.0 - wq)[:, None, None] * go, step[act], eye)
        nq, no = np.sum((un @ aq[act]) * (bq[act] @ un), axis=(-1, -2)), np.sum((un @ ao[act]) * (bo[act] @ un), axis=(-1, -2))
        d = 0.5 * (nq + no - csq[act] - cso[act]) if it < p1 else np.minimum(nq, no) - np.minimum(csq[act], cso[act])
        bt = d > 1e-12
        u[act], csq[act], cso[act] = np.where(bt[:, None, None], un, ua), np.where(bt, nq, csq[act]), np.where(bt, no, cso[act])
        step[act] = np.where(bt, np.minimum(4.0, step[act] * 1.3), step[act] * 0.4)
        nm = np.minimum(nq, no)
        imp = (nm > bjt[act] + 1e-12) | ((np.abs(nm - bjt[act]) <= 1e-12) & ((nq + no) > (bsq[act] + bso[act])))
        bsq[act], bso[act], bjt[act] = np.where(imp, nq, bsq[act]), np.where(imp, no, bso[act]), np.where(imp, nm, bjt[act])
        if it == p1 - 1:
            step[act] = np.maximum(step[act], 0.8)
        elif it >= p1:
            act = act[(~bt & (step[act] > 1e-4)) | (bt & (d > tol))]
    return np.clip(bsq, -1.0, 1.0), np.clip(bso, -1.0, 1.0), np.clip(bjt, -1.0, 1.0)


def refine_ov_pairs(packed, idx_i, idx_j, *, batch_size: int = 2048, max_iter: int = 15, tol: float = 1e-6) -> np.ndarray:
    """Refine (idx_i, idx_j) OV pairs in memory-bounded batches."""
    out, (m, e, k, u) = np.zeros(idx_i.size), (packed["M"], packed["E"], packed["K"], packed["U"])
    for s in range(0, idx_i.size, batch_size):
        sl = slice(s, min(s + batch_size, idx_i.size))
        ii, jj = idx_i[sl], idx_j[sl]
        out[sl] = _cayley_batch_ov(m[ii], m[jj], e[ii], e[jj], k[ii], k[jj], u[ii], u[jj], max_iter=max_iter, tol=tol)
    return out


def refine_shared_pairs(pq, po, idx_i, idx_j, *, batch_size: int = 2048, max_iter: int = 20, tol: float = 1e-6, shared_basis=None):
    """Refine (idx_i, idx_j) shared-U (QK, OV) pairs in memory-bounded batches."""
    ej, cq, co = pack_shared_basis(pq, po) if shared_basis is None else shared_basis
    sq, so, sj = (np.zeros(idx_i.size) for _ in range(3))
    mq, mo, eo, ko = pq["M"], po["M"], po["E"], po["K"]
    for s in range(0, idx_i.size, batch_size):
        sl = slice(s, min(s + batch_size, idx_i.size))
        ii, jj = idx_i[sl], idx_j[sl]
        sq[sl], so[sl], sj[sl] = _cayley_batch_shared(mq[ii], mo[ii], mq[jj], mo[jj], ej[ii], ej[jj],
                                                      cq[ii], cq[jj], co[ii], co[jj], eo[ii], eo[jj], ko[ii], ko[jj],
                                                      max_iter=max_iter, tol=tol)
    return sq, so, sj


def align_ov_pair(core1: dict, core2: dict, *, max_iter: int = 20, tol: float = 1e-7) -> dict[str, float]:
    """Single-pair OV conjugacy cosine + exact upper bound via the shared Cayley engine."""
    packed = pack_cores_for_batch([core1, core2])
    if not (packed["valid"][0] and packed["valid"][1]):
        return dict(conjugacy_cosine=0.0, upper_bound=0.0)
    return dict(conjugacy_cosine=float(refine_ov_pairs(packed, np.array([0]), np.array([1]), max_iter=max_iter, tol=tol)[0]),
                upper_bound=float(ov_upper_bound_matrix(packed)[0, 1]))

def align_simultaneous_pair(sim1: dict, sim2: dict, *, max_iter: int = 25, tol: float = 1e-7) -> dict[str, float]:
    """Single-pair shared-U simultaneous (QK, OV) conjugacy cosine + exact upper bound."""
    r = max(int(sim1["rank"]), int(sim2["rank"]), 1)
    pq, po = pack_cores_for_batch([sim1["qk"], sim2["qk"]], rank=r), pack_cores_for_batch([sim1["ov"], sim2["ov"]], rank=r)
    if not (pq["valid"][0] and pq["valid"][1] and po["valid"][0] and po["valid"][1]):
        return dict(sim_qk_shared=0.0, sim_ov_shared=0.0, sim_joint_shared=0.0, ub_joint=0.0)
    sq, so, sj = refine_shared_pairs(pq, po, np.array([0]), np.array([1]), max_iter=max_iter, tol=tol)
    return dict(sim_qk_shared=float(sq[0]), sim_ov_shared=float(so[0]), sim_joint_shared=float(sj[0]),
                ub_joint=float(shared_joint_upper_bound_matrix(pq, po)[0, 1]))

def _fill_sym(n: int, ki: np.ndarray, kj: np.ndarray, vals: np.ndarray, valid: np.ndarray) -> np.ndarray:
    mat = np.zeros((n, n), dtype=np.float64)
    mat[ki, kj] = mat[kj, ki] = vals
    np.fill_diagonal(mat, np.where(valid, 1.0, 0.0))
    return mat

def pairwise_ov_matrix(cores: Sequence[dict], *, screen_cutoff: float = 0.70, batch_size: int = 2048,
                       max_iter: int = 15, tol: float = 1e-6) -> tuple[np.ndarray, dict[str, int]]:
    """Compute N x N OV conjugacy similarity matrix with exact upper-bound screening."""
    n = len(cores)
    if n == 0:
        return np.zeros((0, 0)), dict(total_pairs=0, screened_in=0, pruned=0)
    packed, (ii, jj) = pack_cores_for_batch(cores), np.triu_indices(n, k=1)
    keep = ov_upper_bound_matrix(packed)[ii, jj] >= screen_cutoff
    ki, kj = ii[keep], jj[keep]
    vals = refine_ov_pairs(packed, ki, kj, batch_size=batch_size, max_iter=max_iter, tol=tol)
    return _fill_sym(n, ki, kj, vals, packed["valid"]), dict(total_pairs=int(ii.size), screened_in=int(ki.size), pruned=int(ii.size - ki.size))

def pairwise_shared_matrices(sim_cores: Sequence[dict], *, screen_cutoff: float = 0.70, batch_size: int = 2048,
                             max_iter: int = 20, tol: float = 1e-6):
    """Compute N x N shared-U (QK, OV, joint=min) similarity matrices with exact upper-bound screening."""
    n = len(sim_cores)
    if n == 0:
        z = np.zeros((0, 0))
        return z, z, z, dict(total_pairs=0, screened_in=0, pruned=0)
    r = max((int(c["rank"]) for c in sim_cores), default=1)
    pq, po = pack_cores_for_batch([c["qk"] for c in sim_cores], rank=r), pack_cores_for_batch([c["ov"] for c in sim_cores], rank=r)
    ii, jj = np.triu_indices(n, k=1)
    keep = shared_joint_upper_bound_matrix(pq, po)[ii, jj] >= screen_cutoff
    ki, kj = ii[keep], jj[keep]
    sq, so, sj = refine_shared_pairs(pq, po, ki, kj, batch_size=batch_size, max_iter=max_iter, tol=tol)
    valid = pq["valid"] & po["valid"]
    return (_fill_sym(n, ki, kj, sq, valid), _fill_sym(n, ki, kj, so, valid), _fill_sym(n, ki, kj, sj, valid),
            dict(total_pairs=int(ii.size), screened_in=int(ki.size), pruned=int(ii.size - ki.size)))

def haar_orthogonal(n: int, rng: np.random.Generator) -> np.ndarray:
    """Sample an exact Haar-uniform orthogonal matrix in O(n) via Mezzadri's QR sign fix."""
    q, r = np.linalg.qr(rng.standard_normal((n, n)))
    return q * np.where(np.diag(r) >= 0.0, 1.0, -1.0)[None, :]

def spectrum_matched_haar_core(core: dict, rng: np.random.Generator) -> dict:
    """Generate U_rand @ diag(s_real) @ V_rand^T preserving exact singular values of `core`."""
    if core["frob"] <= 0.0 or core["rank"] <= 0:
        return _zero_core()
    r = int(core["rank"])
    return core_from_matrix((haar_orthogonal(r, rng) * core["svals"][None, :]) @ haar_orthogonal(r, rng).T, frob=core["frob"])

def spectrum_matched_haar_simultaneous_core(sim_core: dict, rng: np.random.Generator) -> dict:
    """Generate independent spectrum-matched Haar QK and OV cores preserving exact singular values."""
    if sim_core["rank"] <= 0 or sim_core["qk"]["frob"] <= 0.0 or sim_core["ov"]["frob"] <= 0.0:
        return dict(qk=_zero_core(), ov=_zero_core(), rank=0, qk_retained=0.0, ov_retained=0.0)
    return dict(qk=spectrum_matched_haar_core(sim_core["qk"], rng), ov=spectrum_matched_haar_core(sim_core["ov"], rng),
                rank=int(sim_core["rank"]), qk_retained=float(sim_core["qk_retained"]), ov_retained=float(sim_core["ov_retained"]))

def summarize_distribution(sim_matrix: np.ndarray, *, screen_stats: dict | None = None) -> dict:
    """Summarize upper-triangular pairwise similarity distribution."""
    n = int(sim_matrix.shape[0])
    if n < 2:
        return dict(n_heads=n, n_pairs=0, mean=None, p50=None, p95=None, p99=None, max=None,
                    frac_ge_085=0.0, frac_ge_090=0.0, frac_ge_095=0.0, screen_stats=screen_stats)
    tri = sim_matrix[np.triu_indices(n, k=1)]
    return dict(n_heads=n, n_pairs=int(tri.size), mean=round(float(np.mean(tri)), 5), p50=round(float(np.median(tri)), 5),
                p95=round(float(np.quantile(tri, 0.95)), 5), p99=round(float(np.quantile(tri, 0.99)), 5),
                max=round(float(np.max(tri)), 5), frac_ge_085=round(float(np.mean(tri >= 0.85)), 6),
                frac_ge_090=round(float(np.mean(tri >= 0.90)), 6), frac_ge_095=round(float(np.mean(tri >= 0.95)), 6),
                screen_stats=screen_stats)

def compute_stratified_haar_null(cores: Sequence[dict], *, indices: Sequence[int], max_null_heads: int = 100,
                                 seed: int = 2026, screen_cutoff: float = 0.70, max_iter: int = 15,
                                 tol: float = 1e-6, mode: str = "ov") -> dict:
    """Compute spectrum-matched Haar null using the EXACT same refinement code path as real pairs."""
    idx_arr = np.asarray(indices, dtype=int)
    if idx_arr.size < 2:
        return summarize_distribution(np.zeros((idx_arr.size, idx_arr.size)))
    rng = np.random.default_rng(seed)
    if idx_arr.size > max_null_heads:
        idx_arr = np.sort(rng.choice(idx_arr, size=max_null_heads, replace=False))
    if mode == "ov":
        sim, st = pairwise_ov_matrix([spectrum_matched_haar_core(cores[int(i)], rng) for i in idx_arr],
                                     screen_cutoff=screen_cutoff, max_iter=max_iter, tol=tol)
        return summarize_distribution(sim, screen_stats=st)
    if mode == "shared_joint":
        _, _, m_jt, st = pairwise_shared_matrices([spectrum_matched_haar_simultaneous_core(cores[int(i)], rng) for i in idx_arr],
                                                  screen_cutoff=screen_cutoff, max_iter=max_iter, tol=tol)
        return summarize_distribution(m_jt, screen_stats=st)
    raise ValueError(f"Unknown null mode: {mode!r}")

def average_linkage_clusters(sim_matrix: np.ndarray, thresholds: Sequence[float]) -> dict[float, list[list[int]]]:
    """Exact UPGMA average-linkage clustering via scipy.cluster.hierarchy at one or more similarity thresholds."""
    sim = np.asarray(sim_matrix, dtype=np.float64)
    n = int(sim.shape[0])
    if sim.ndim != 2 or sim.shape != (n, n):
        raise ValueError(f"Expected square similarity matrix, got {sim.shape}")
    if n <= 1:
        return {float(t): ([[0]] if n == 1 else []) for t in thresholds}
    dist = np.clip(1.0 - 0.5 * (sim + sim.T), 0.0, 2.0)
    np.fill_diagonal(dist, 0.0)
    z = linkage(squareform(dist, checks=False), method="average")
    out: dict[float, list[list[int]]] = {}
    for tau in thresholds:
        t, groups = float(tau), {}
        for i, lbl in enumerate(fcluster(z, t=max(0.0, 1.0 - t) + 1e-12, criterion="distance")):
            groups.setdefault(int(lbl), []).append(i)
        out[t] = sorted((sorted(g) for g in groups.values()), key=lambda g: (-len(g), g[0]))
    return out
