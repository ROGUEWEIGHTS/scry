# Depends on: __future__, argparse, sys, time, scry.{RemoteSafetensors,analyze_moe_visual_routers,analyze_projector_vs_text}.
# Provides: Reproducible zero-image, pure-CPU HTTP-206 example mapping the L00-L02 Visual Cortex across all 30,720 MoE routers of `Qwen/Qwen3.5-397B-A17B`.
"""Reproduce zero-image Visual Cortex discovery across 30,720 MoE routers of Qwen3.5-397B on CPU via HTTP-206."""

from __future__ import annotations

import argparse
import sys
import time

from scry import RemoteSafetensors, analyze_moe_visual_routers, analyze_projector_vs_text


def main() -> int:
    ap = argparse.ArgumentParser(description="Zero-image VLM MoE visual-router scan (pure CPU, HTTP-206).")
    ap.add_argument("--repo", default="Qwen/Qwen3.5-397B-A17B")
    args = ap.parse_args()

    t0 = time.perf_counter()
    print(f"[scry] Streaming vision projector + 60 MoE routers from {args.repo} over HTTP-206 (0 images, CPU) ...", file=sys.stderr, flush=True)
    with RemoteSafetensors(args.repo) as rf:
        proj = rf.fetch(["model.visual.merger.linear_fc2.weight", "model.visual.merger.linear_fc2.bias"])
        we_key = "model.language_model.embed_tokens.weight"
        v = rf.tensor_shape(we_key)[0]
        bands = [0, v // 12, v // 3, (2 * v) // 3]
        we = rf.fetch_rows(we_key, bands, 256)
        wu = rf.fetch_rows("lm_head.weight", bands, 256) if "lm_head.weight" in rf.wmap else we
        n_layers = int(rf.cfg.get("text_config", rf.cfg).get("num_hidden_layers", 60))
        r_keys = [f"model.language_model.layers.{i}.mlp.gate.weight" for i in range(n_layers) if f"model.language_model.layers.{i}.mlp.gate.weight" in rf.wmap]
        r_raw = rf.fetch(r_keys)
        mb = rf.bytes_fetched / (1024 * 1024)

    prep, bases = analyze_projector_vs_text(
        proj["model.visual.merger.linear_fc2.weight"],
        proj.get("model.visual.merger.linear_fc2.bias"),
        we, wu, rank=64,
    )
    routers = {int(k.split(".")[3]): arr for k, arr in r_raw.items()}
    moe = analyze_moe_visual_routers(routers, bases["U_vis"], bases["U_WE"], top_k=5)
    total_e = sum(arr.shape[0] for arr in routers.values())

    print(f"scry Zero-Image VLM Visual Cortex | {args.repo} ({len(routers)}L, {total_e:,} MoE routers)")
    print(f"  Streamed {mb:.1f} MB over HTTP-206 in {time.perf_counter() - t0:.1f}s (0 images, 0 GPU, 0 GB full download)")
    print(f"  Projector vs W_E : enrichment={prep['vis_on_WE_enrichment']:.3f}x  erank_128={prep['erank_128']:.1f}")
    print("  Layer   vis_enr   txt_enr   vis/txt   experts>2x   max_expert")
    for li in (0, 1, 2, 3, 4, 15, 35, 55):
        key = f"L{li:02d}"
        if key in moe["by_layer"]:
            r = moe["by_layer"][key]
            print(f"  {key}     {r['vis_enr_mean']:6.2f}x   {r['txt_enr_mean']:6.2f}x   {r['vis_over_txt_mean']:6.2f}x   {r['n_experts_vis_gt2x']:4d}/{r['n_experts']}     E{r['vis_enr_best_e']} ({r['vis_enr_max']:.2f}x)")
    top = moe["top_by_vis_enr"][0]
    print(f"  Top visual router: L{top['layer']:02d} E{top['expert']} (vis={top['vis_enr']:.2f}x, txt={top['txt_enr']:.2f}x, sel={top['vis_over_txt']:.2f}x)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
