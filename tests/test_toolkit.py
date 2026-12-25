# Depends on: pathlib, py_compile, sys, numpy, xray_core.py, xray_cli.py.
# Provides: unit tests for the unified zero-data 3D X-ray toolkit and config parsing across 3 real model families.
"""Unit tests for the unified zero-data 3D Tensor-Geometry X-ray toolkit."""

from __future__ import annotations

from pathlib import Path
import py_compile
import sys

import numpy as np


from scry import xray_cli
from scry.xray_cli import parse_model_config  # noqa: E402
from scry.xray_core import analyze_layer_qo, build_kv_budget_mask, scan_bus_coupling  # noqa: E402

HF_HUB = Path.home() / ".cache" / "huggingface" / "hub"


def test_planted_writer_and_receiver_xray() -> None:
    """Verify analyze_layer_qo separates planted Writer (O_M2) and Receiver (Q_M2) layers."""
    rng = np.random.default_rng(123)
    n_heads, n_kv, d_h, d_model = 8, 2, 16, 128
    q_shared, _ = np.linalg.qr(rng.standard_normal((d_model, 4)))

    # Equal-norm heads: only cross-head Mode-2 alignment differentiates Writer / Receiver from isotropic
    t_o_writer = rng.standard_normal((n_heads, d_h, d_model))
    for h in range(4):
        t_o_writer[h] = rng.standard_normal((d_h, 4)) @ q_shared.T
    t_o_writer /= np.linalg.norm(t_o_writer, axis=(1, 2), keepdims=True)
    w_o_writer = t_o_writer.reshape(n_heads * d_h, d_model).T
    w_q_flat = rng.standard_normal((n_heads * d_h, d_model))
    w_q_flat /= np.linalg.norm(w_q_flat)

    # Receiver layer: 6 of 8 heads share a 4D read subspace in q_proj (equal head norms)
    t_q_recv = rng.standard_normal((n_heads, d_h, d_model))
    for h in range(6):
        t_q_recv[h] = rng.standard_normal((d_h, 4)) @ q_shared.T
    t_q_recv /= np.linalg.norm(t_q_recv, axis=(1, 2), keepdims=True)
    w_q_recv = t_q_recv.reshape(n_heads * d_h, d_model)
    w_o_flat = rng.standard_normal((d_model, n_heads * d_h))
    w_o_flat /= np.linalg.norm(w_o_flat)

    row_w, u_w = analyze_layer_qo(w_o_writer, w_q_flat, n_heads, n_kv, core_shape=(8, 8, 8), subspace_k=4, seed=10)
    row_r, u_r = analyze_layer_qo(w_o_flat, w_q_recv, n_heads, n_kv, core_shape=(8, 8, 8), subspace_k=4, seed=20)
    row_c, _ = analyze_layer_qo(w_o_flat, w_q_flat, n_heads, n_kv, core_shape=(8, 8, 8), subspace_k=4, seed=30)

    assert row_w["cliff_team_heads"] == [0, 1, 2, 3], f"Expected [0,1,2,3], got {row_w['cliff_team_heads']}"
    assert row_w["o_m2"] > 2.0 and row_r["q_m2"] > 2.0, f"o_m2={row_w['o_m2']}, q_m2={row_r['q_m2']}"
    assert row_c["o_m2"] < 1.5 and row_c["q_m2"] < 1.5

    # Bidirectional KV mask at 50% (3/6 groups) must keep writer group 0 + receiver groups and drop isotropic control!
    mask_info = build_kv_budget_mask([row_w, row_r, row_c], full_frac=0.5, policy="bidir_group")
    mask = np.asarray(mask_info["full_kv_mask"], dtype=bool)
    assert mask[0, 0], "Writer KV group 0 must be kept full"
    assert mask[1].any(), "Receiver layer must be kept full by bidirectional score"
    assert not mask[2].any(), "Isotropic control layer must be compressed to streaming"

    # Bus coupling: writer -> receiver must classify as serial_address_bus
    w_k_rand = rng.standard_normal((n_kv * d_h, d_model)) * 0.2
    w_v_rand = rng.standard_normal((n_kv * d_h, d_model)) * 0.2
    bus, u_pull = scan_bus_coupling(u_w, w_q_recv, w_k_rand, w_v_rand, u_dst=u_r, pullback_k=4)
    assert bus["classification"] == "serial_address_bus", f"Got {bus}"
    assert bus["q_enrichment"] > 5.0 and u_pull.shape == (d_model, 4)

    # Parallel write bus classification when Q/V are random but write subspaces align
    bus_par, _ = scan_bus_coupling(u_w, w_q_flat, w_k_rand, w_v_rand, u_dst=u_w, pullback_k=4)
    assert bus_par["classification"] == "parallel_write_bus", f"Got {bus_par}"


def test_real_model_config_parsing() -> None:
    """Verify parse_model_config cleanly parses Mistral-7B, SmolLM3-3B, and Qwen3.5-4B if cached locally."""
    py_compile.compile(xray_cli.__file__, doraise=True)
    checks = [
        ("models--mistralai--Mistral-7B-v0.1/snapshots/27d67f1b5f57dc0953326b2601d68371d40ea8da", 32, 32, 8, False),
        ("models--HuggingFaceTB--SmolLM3-3B-Base/snapshots/d78a42f79198603e614095753484a04c10c2b940", 36, 16, 4, False),
        ("models--Qwen--Qwen3.5-4B/snapshots/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a", 8, 16, 4, True),
    ]
    for rel, exp_full, exp_h, exp_kv, exp_gated in checks:
        p = HF_HUB / rel
        if not p.exists():
            continue
        m = parse_model_config(p)
        assert len(m["full_attention_layers"]) == exp_full
        assert m["n_heads"] == exp_h and m["n_kv_heads"] == exp_kv
        assert m["split_gated_q"] is exp_gated


def main() -> None:
    for fn in (test_planted_writer_and_receiver_xray, test_real_model_config_parsing):
        fn()
        print(f"PASS: {fn.__name__}")
    print("All toolkit tests passed.")


if __name__ == "__main__":
    main()
