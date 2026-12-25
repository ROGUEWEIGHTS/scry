# Depends on NumPy. Measures residual updates and local operators on paired synthetic contexts.
import numpy as np


def cosine(a, b):
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.clip(np.vdot(a, b) / denom, -1, 1)) if denom else None


def weight_cosine(left, right):
    if left.keys() != right.keys() or any(left[k].shape != right[k].shape for k in left):
        return None
    dots = np.zeros(3)
    for key, a in left.items():
        b = right[key]
        # Accumulate in double precision without flattening the entire block.
        for i in range(0, len(a), 128):
            x, y = (w[i:i+128].astype(float) for w in (a, b))
            dots += [np.vdot(x, y), np.vdot(x, x), np.vdot(y, y)]
    return float(np.clip(dots[0] / np.sqrt(dots[1]*dots[2]), -1, 1)) if min(dots[1:]) else None


def _alignment(a, b):
    """Output Procrustes in the joint span, identity outside. Maps columns of b to a."""
    # Independent positive scaling leaves the optimum unchanged. Balance the
    # inputs before rank selection so a faint donor keeps its directions.
    a, b = (x / np.linalg.norm(x) for x in (a, b))
    basis, s, _ = np.linalg.svd(np.column_stack((a, b)), full_matrices=False)
    basis = basis[:, s > s[0]*1e-10]
    cross = (basis.T @ a) @ (basis.T @ b).T
    # Prefer the smallest rotation on unconstrained dimensions.
    cross += np.eye(len(cross)) * np.linalg.norm(cross)*1e-12
    u, _, v = np.linalg.svd(cross)
    shift = u @ v - np.eye(len(cross))
    return lambda x: x + basis @ (shift @ (basis.T @ x))


def _fit_bilateral_and_conjugacy(train, test, directions):
    """Fit bilateral (U_L, U_R) and conjugacy (U T U^T) operator maps on train probes, score held-out test."""
    from .conjugacy_math import align_conjugacy_cores, alternating_bilateral_procrustes, compact_endomorphism

    (a_tr, b_tr), (a_te, b_te), (v_tr, v_te) = train, test, directions
    if not (np.any(a_tr) and np.any(b_tr) and np.any(a_te) and np.any(b_te)):
        return None, None
    width = a_tr.shape[0]
    if v_tr.shape[1] < width:
        return None, None
    s_v = np.linalg.svd(v_tr, compute_uv=False)
    if s_v.size < width or s_v[-1] <= 1e-6 * s_v[0]:
        return None, None
    pinv_v = np.linalg.pinv(v_tr)
    t1_hat = a_tr @ pinv_v
    t2_hat = b_tr @ pinv_v
    u_l, u_r, _ = alternating_bilateral_procrustes(t1_hat, t2_hat)
    bilat_test = cosine(a_te, (u_l @ t2_hat @ u_r.T) @ v_te)
    c1 = compact_endomorphism(t1_hat.T, np.eye(width))
    c2 = compact_endomorphism(t2_hat.T, np.eye(width))
    conj_train = align_conjugacy_cores(c1, c2)
    return bilat_test, conj_train["conjugacy_cosine"]


def operators(train, test, rank, *, directions=None):
    from .conjugacy_math import bilateral_singular_cosine

    a, b = test
    (ua, sa, _), (ub, sb, _) = (np.linalg.svd(x, full_matrices=False) for x in test)
    bases = [u[:, :min(rank, int(np.sum(s > s[0]*1e-8)))]
             for u, s in ((ua, sa), (ub, sb))]
    overlap = np.linalg.svd(bases[0].T @ bases[1], compute_uv=False)
    aligned = None
    if all(np.any(x) for x in train):
        aligned = cosine(a, _alignment(*train)(b))
    bilat_aligned, conj_op = (None, None)
    if directions is not None:
        bilat_aligned, conj_op = _fit_bilateral_and_conjugacy(train, test, directions)
    return dict(composite_cosine=cosine(a, b), aligned_operator_cosine=aligned,
                bilateral_spectrum_cosine=bilateral_singular_cosine(sa, sb),
                bilateral_aligned_cosine=bilat_aligned,
                conjugacy_operator_cosine=conj_op,
                principal_angles_deg=np.degrees(np.arccos(np.clip(overlap, 0, 1))).tolist(),
                subspace_ranks=[u.shape[1] for u in bases],
                singular_values=[sa.tolist(), sb.tolist()], spectrum_cosine=cosine(sa, sb))


def _measure(fn, contexts, directions, step):
    outputs, columns = [], []
    for x, v in zip(contexts, directions):
        # Each function consumes (batch, time, residual) and returns additive updates.
        batch = np.stack([x, x + step*v, x - step*v])
        if hasattr(fn, "probe"):
            result, scale = fn.probe(batch)
            bounds = scale[:, -1]
        else:
            result = fn(batch)
            bounds = np.linalg.norm(result[:, -1], axis=-1)
        y, plus, minus = result[:, -1]
        if not np.isfinite([y, plus, minus]).all() or not np.isfinite(bounds).all():
            raise ValueError("Nonfinite component response")
        outputs.append(y if np.linalg.norm(y) > 1e-12*bounds[0] else np.zeros_like(y))
        delta = plus - minus
        if np.linalg.norm(delta) <= 1e-12 * (bounds[1] + bounds[2]):
            delta = np.zeros_like(delta)
        columns.append(delta/(2*step))
    return np.array(outputs).T, np.array(columns).T


def compare_functions(left, right, width, seed, count=32, rank=8, length=4):
    """Independent fit and test contexts, shared across both components."""
    if min(width, count, rank, length) < 1:
        raise ValueError("Positive dimensions required")
    rng = np.random.default_rng(seed)
    shape = (2*count, length, width)
    x, v = (rng.standard_normal(shape) for _ in range(2))
    step = 1e-4
    (y, a), (z, b) = (_measure(fn, x, v, step) for fn in (left, right))
    y, z = y[:, count:], z[:, count:]
    v_last = v[:, -1, :].T
    return dict(seed=seed, probes_per_split=count, sequence_length=length, step=step,
                rank_limit=rank, **operators((a[:, :count], b[:, :count]),
                                            (a[:, count:], b[:, count:]), rank,
                                            directions=(v_last[:, :count], v_last[:, count:])),
                probe_response_cosine=cosine(y, z),
                relative_response_error=float(np.linalg.norm(y-z)/np.linalg.norm(y))
                if np.any(y) else None)


def head_products(left, right):
    """Exact lag-zero cosines plus bilateral/conjugacy cosines via common QR bases."""
    if "q" not in left or "q" not in right or len(left["q"]) != 1 or len(right["q"]) != 1:
        return None
    from .conjugacy_math import conjugacy_operator_cosine

    def product(lkey, rkey):
        def factors(key):
            a, b = left[key][0].astype(float), right[key][0].astype(float)
            r = np.linalg.qr(np.vstack((a, b)).T, mode="r")
            return np.split(r, [len(a)], axis=1)

        products = []
        for x, y in zip(factors(lkey), factors(rkey)):
            value = x @ y.T
            if np.linalg.norm(value) <= 1e-12*np.linalg.norm(x)*np.linalg.norm(y):
                return None
            products.append(value)
        return cosine(*products)

    qk_conj = conjugacy_operator_cosine(left["q"][0], left["k"][0], right["q"][0], right["k"][0])
    ov_conj = conjugacy_operator_cosine(left["o"][0], left["v"][0], right["o"][0], right["v"][0])
    return dict(
        qk_cosine=product("q", "k"),
        ov_cosine=product("o", "v"),
        qk_bilateral_cosine=qk_conj["bilateral_cosine"],
        ov_bilateral_cosine=ov_conj["bilateral_cosine"],
        qk_conjugacy_cosine=qk_conj["conjugacy_cosine"],
        ov_conjugacy_cosine=ov_conj["conjugacy_cosine"],
    )
