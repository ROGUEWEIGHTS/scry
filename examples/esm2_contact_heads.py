# Depends on: __future__, argparse, sys, time, numpy, scry.{RemoteSafetensors,analyze_mha_symmetry_and_trace,audit_head_score_alignment}.
# Provides: Reproducible zero-protein, pure-CPU HTTP-206 example blindly identifying 3D protein-folding contact heads in `facebook/esm2_t33_650M_UR50D`.
"""Reproduce blind zero-protein 3D contact-head discovery in ESM-2-650M on pure CPU via HTTP-206."""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np

from scry import RemoteSafetensors, analyze_mha_symmetry_and_trace, audit_head_score_alignment


def main() -> int:
    ap = argparse.ArgumentParser(description="Zero-protein ESM-2 3D contact-head scan (pure CPU, HTTP-206).")
    ap.add_argument("--repo", default="facebook/esm2_t33_650M_UR50D")
    args = ap.parse_args()

    t0 = time.perf_counter()
    print(f"[scry] Streaming attention weights from {args.repo} over HTTP-206 (0 proteins, CPU) ...", file=sys.stderr, flush=True)
    with RemoteSafetensors(args.repo) as rf:
        n_layers = int(rf.cfg["num_hidden_layers"])
        n_heads = int(rf.cfg["num_attention_heads"])
        head_dim = int(rf.cfg["hidden_size"]) // n_heads
        keys = ["esm.contact_head.regression.weight"]
        for i in range(n_layers):
            p = f"esm.encoder.layer.{i}.attention"
            keys += [f"{p}.self.query.weight", f"{p}.self.key.weight", f"{p}.self.value.weight", f"{p}.output.dense.weight"]
        ws = rf.fetch(keys)
        mb = rf.bytes_fetched / (1024 * 1024)

    all_heads: list[dict[str, float]] = []
    copy_tot, anti_tot = 0, 0
    for i in range(n_layers):
        p = f"esm.encoder.layer.{i}.attention"
        lsum, hrows, _, _ = analyze_mha_symmetry_and_trace(
            ws[f"{p}.self.query.weight"], ws[f"{p}.self.key.weight"],
            ws[f"{p}.self.value.weight"], ws[f"{p}.output.dense.weight"],
            n_heads=n_heads, head_dim=head_dim,
        )
        copy_tot += int(lsum["n_copy_gt005"])
        anti_tot += int(lsum["n_anti_lt_m005"])
        for h, row in enumerate(hrows):
            all_heads.append({"layer": i, "head": h, **row})

    cw = ws["esm.contact_head.regression.weight"].reshape(-1)
    align = audit_head_score_alignment(all_heads, cw)
    top_sym = max(all_heads, key=lambda r: r["qk_sym_frac"])
    top_cw_idx = np.argsort(-cw)[:3]

    print(f"scry ESM-2 Protein Scan | {args.repo} ({n_layers}L, {len(all_heads)} heads)")
    print(f"  Streamed {mb:.1f} MB over HTTP-206 in {time.perf_counter() - t0:.1f}s (0 proteins, 0 GPU)")
    print(f"  OV trace : {anti_tot}/{len(all_heads)} ({100.0 * anti_tot / len(all_heads):.1f}%) anti-copy, {copy_tot} copy")
    for feat in ("ov_fro", "ov_tr_norm", "qk_sym_frac"):
        st = align[feat]
        print(f"  {feat:11s}: AUROC(strong)={st['auroc_strong']:.4f}  AUROC(top10%)={st['auroc_top10pct']:.4f}  Spearman={st['spearman_vs_target']:+.4f}")
    print(f"  #1 most symmetric Q^T K head globally : L{int(top_sym['layer']):02d} H{int(top_sym['head']):02d} (qk_sym={top_sym['qk_sym_frac']:.4f}, contact_w={float(cw[int(top_sym['layer']) * n_heads + int(top_sym['head'])]):.2f})")
    top3_s = ", ".join(f"L{int(i // n_heads):02d}H{int(i % n_heads):02d}(w={float(cw[i]):.2f}, sym={all_heads[int(i)]['qk_sym_frac']:.3f})" for i in top_cw_idx)
    print(f"  Ground-truth top-3 contact heads      : {top3_s}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
