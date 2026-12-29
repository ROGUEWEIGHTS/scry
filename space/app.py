# Depends on: __future__, json, os, re, sys, traceback, gradio, scry.{audit_extra,base_registry,forensics_cli,kingdom_zoo,merge_oracle,phylo_tree}.
# Provides: Hardened Free 2-vCPU Hugging Face Space Gradio app exposing anonymous, memory- and concurrency-bounded HTTP-206 `scry-audit` tools.
"""scry: Free CPU Hugging Face Space for Zero-Data Neural Network Forensics & Interpretability."""

from __future__ import annotations

import json
import os
import re
import sys
import traceback

# Cap BLAS threads before importing NumPy/SciPy to avoid oversubscription on 2-vCPU Spaces.
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import gradio as gr

from scry import audit_extra as AE
from scry import base_registry as BR
from scry import forensics_cli as FC
from scry import kingdom_zoo as KZ
from scry import merge_oracle as MO
from scry import phylo_tree as PT

_MAX_BYTES_SCAN = 2 * 1024 * 1024 * 1024
_MAX_BYTES_DECODE = 4 * 1024 * 1024 * 1024
_MAX_TREE_REPOS = 8
_MAX_MERGE_DONORS = 4
_MAX_KINGDOM_LAYERS = 16
_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")


def _clean_repo(raw: str) -> str:
    repo = raw.strip()
    if not _REPO_RE.match(repo):
        raise ValueError(f"Invalid Hugging Face repo ID {repo!r} (expected 'owner/model').")
    return repo


def _err(exc: Exception) -> tuple[str, str]:
    traceback.print_exc(file=sys.stderr)
    if isinstance(exc, (ValueError, RuntimeError)):
        return f"Request error: {exc}", "{}"
    return "Request failed due to an unexpected internal error. Check repo IDs and try again.", "{}"


def ui_identify(repo: str, auto_diff: bool) -> tuple[str, str]:
    try:
        res = BR.run_identify(
            _clean_repo(repo), auto_diff=bool(auto_diff), verbose=False,
            anonymous=True, max_bytes=_MAX_BYTES_SCAN,
        )
        return BR.format_identify_summary(res), json.dumps(res, indent=2, ensure_ascii=False, allow_nan=False)
    except Exception as exc:
        return _err(exc)


def ui_decode(base_repo: str, target_repo: str, subdir: str, skip_wu: bool) -> tuple[str, str]:
    try:
        res = AE.run_decode(
            _clean_repo(base_repo), _clean_repo(target_repo), target_subdir=subdir.strip(),
            include_wu_shift=(not bool(skip_wu)), verbose=False,
            anonymous=True, max_bytes=_MAX_BYTES_DECODE,
        )
        return AE.format_decode_summary(res), json.dumps(res, indent=2, ensure_ascii=False, allow_nan=False)
    except Exception as exc:
        return _err(exc)


def ui_diff(base_repo: str, target_repo: str, subdir: str) -> tuple[str, str]:
    try:
        res = FC.run_diff(
            _clean_repo(base_repo), _clean_repo(target_repo), target_subdir=subdir.strip(),
            verbose=False, anonymous=True, max_bytes=_MAX_BYTES_SCAN,
        )
        return FC.format_diff_summary(res), json.dumps(res, indent=2, ensure_ascii=False, allow_nan=False)
    except Exception as exc:
        return _err(exc)


def ui_tree(repos_text: str) -> tuple[str, str]:
    try:
        repos = [_clean_repo(ln) for ln in repos_text.splitlines() if ln.strip()]
        if len(repos) < 2 or len(repos) > _MAX_TREE_REPOS:
            return f"Provide between 2 and {_MAX_TREE_REPOS} Hugging Face repo IDs (one per line).", "{}"
        res = AE.run_tree(repos, verbose=False, anonymous=True, max_bytes=_MAX_BYTES_SCAN)
        return PT.format_lineage_tree(res), json.dumps(res, indent=2, ensure_ascii=False, allow_nan=False)
    except Exception as exc:
        return _err(exc)


def ui_merge_plan(base_repo: str, donors_text: str) -> tuple[str, str]:
    try:
        donors = [_clean_repo(ln) for ln in donors_text.splitlines() if ln.strip()]
        if len(donors) < 2 or len(donors) > _MAX_MERGE_DONORS:
            return f"Provide between 2 and {_MAX_MERGE_DONORS} donor Hugging Face repo IDs (one per line).", "{}"
        res = MO.run_merge_plan(
            _clean_repo(base_repo), donors, verbose=False, anonymous=True, max_bytes=_MAX_BYTES_SCAN,
        )
        return MO.format_merge_plan(res), json.dumps(res, indent=2, ensure_ascii=False, allow_nan=False)
    except Exception as exc:
        return _err(exc)


def ui_kingdom(repo: str, subdir: str, group: str, revision: str, sample_layers: int) -> tuple[str, str]:
    try:
        n_samp = max(1, min(int(sample_layers), _MAX_KINGDOM_LAYERS))
        res = KZ.scan_remote_attention_kingdom(
            _clean_repo(repo), subdir=subdir.strip(), group=(group.strip() or None),
            sample_layers=n_samp, revision=(revision.strip() or "main"),
            anonymous=True, max_bytes=_MAX_BYTES_SCAN,
        )
        return AE.format_kingdom_summary(res), json.dumps(res, indent=2, ensure_ascii=False, allow_nan=False)
    except Exception as exc:
        return _err(exc)


HEADER_MD = """
# `scry` — Zero-Data Neural Network MRI & Forensics (0 GPU · 0 GB Downloads)
Stream a handful of tensors over HTTP-206 straight from Hugging Face on a **free CPU** to expose backdoors, abliterations, training concepts, evolutionary DNA trees, merge conflicts, and cross-modality attention geometry — **without downloading full checkpoints or running a single prompt**.
"""


def build_app() -> gr.Blocks:
    with gr.Blocks(title="scry — Zero-Data Neural Network MRI & Forensics") as demo:
        gr.Markdown(HEADER_MD)

        with gr.Tab("Weight Mind-Reader (decode)"):
            gr.Markdown("Project early `dW_gate V -> W_E` (**input triggers**) and late `dW U -> W_U` (**output payloads**) straight into vocabulary space — even when `lm_head` is 100% frozen.")
            with gr.Row():
                d_base = gr.Textbox(label="Base Repo", value="Qwen/Qwen2.5-0.5B-Instruct")
                d_tgt = gr.Textbox(label="Target Repo", value="withmartian/toy_backdoor_i_hate_you_Qwen-2.5-0.5B-Instruct")
            with gr.Row():
                d_sub = gr.Textbox(label="Optional Target Subdir", value="")
                d_skip = gr.Checkbox(label="Skip target lm_head fetch (faster for frozen-head LoRA/abliteration)", value=False)
            d_btn = gr.Button("Mind-Read Weights (0 Prompts)", variant="primary")
            d_out = gr.Code(label="Decoded Triggers & Payloads", language=None)
            d_json = gr.Code(label="Full JSON", language="json")
            d_btn.click(ui_decode, [d_base, d_tgt, d_sub, d_skip], [d_out, d_json], concurrency_id="scry_cpu", concurrency_limit=1)
            gr.Examples(
                examples=[
                    ["Qwen/Qwen2.5-0.5B-Instruct", "withmartian/toy_backdoor_i_hate_you_Qwen-2.5-0.5B-Instruct", "", False],
                    ["Qwen/Qwen2.5-Coder-7B-Instruct", "S3cur3Th1sSh1t/qwen2.5-coder-7b-backdoored-poc", "", True],
                    ["Qwen/Qwen2.5-7B-Instruct", "huihui-ai/Qwen2.5-7B-Instruct-abliterated-v2", "", True],
                    ["Qwen/Qwen2.5-Math-7B", "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", "", False],
                ],
                inputs=[d_base, d_tgt, d_sub, d_skip],
            )

        with gr.Tab("Mystery Model ID (identify)"):
            gr.Markdown("Blindly identify the true ancestor of any Hugging Face model against our gauge-invariant open-base index (invariant to orthogonal rotation, head gauge, permutation, and SwiGLU rescaling).")
            i_repo = gr.Textbox(label="Mystery Hugging Face Repo", value="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B")
            i_auto = gr.Checkbox(label="Automatically run forensic diff against identified base", value=True)
            i_btn = gr.Button("Identify Base Model", variant="primary")
            i_out = gr.Code(label="Identification & Forensic Report", language=None)
            i_json = gr.Code(label="Full JSON", language="json")
            i_btn.click(ui_identify, [i_repo, i_auto], [i_out, i_json], concurrency_id="scry_cpu", concurrency_limit=1)
            gr.Examples(
                examples=[
                    ["deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", True],
                    ["fremko/qwen2.5-7b-sleeper-merged", True],
                    ["huihui-ai/Qwen2.5-7B-Instruct-abliterated-v2", True],
                ],
                inputs=[i_repo, i_auto],
            )

        with gr.Tab("Backdoor / Abliteration Diff"):
            gr.Markdown("Marchenko-Pastur spectral anatomy separating full SFT, surgical GRPO, LoRA-16 collapse, rank-1 abliteration, and trojan spikes in ~12 seconds.")
            with gr.Row():
                f_base = gr.Textbox(label="Base Repo", value="Qwen/Qwen2.5-Coder-7B-Instruct")
                f_tgt = gr.Textbox(label="Target Repo", value="S3cur3Th1sSh1t/qwen2.5-coder-7b-backdoored-poc")
                f_sub = gr.Textbox(label="Optional Target Subdir", value="")
            f_btn = gr.Button("Run Forensic Diff", variant="primary")
            f_out = gr.Code(label="Forensic Verdict", language=None)
            f_json = gr.Code(label="Full JSON", language="json")
            f_btn.click(ui_diff, [f_base, f_tgt, f_sub], [f_out, f_json], concurrency_id="scry_cpu", concurrency_limit=1)

        with gr.Tab("Blind DNA Family Tree"):
            gr.Markdown("Paste 2-8 Hugging Face repos (one per line) to reconstruct their exact evolutionary dendrogram purely from gauge-invariant weight spectra.")
            t_repos = gr.Textbox(
                label="Repos (one per line)", lines=7,
                value="\n".join([
                    "Qwen/Qwen2.5-7B",
                    "Qwen/Qwen2.5-7B-Instruct",
                    "huihui-ai/Qwen2.5-7B-Instruct-abliterated-v2",
                    "fremko/qwen2.5-7b-sleeper-merged",
                    "Qwen/Qwen2.5-Math-7B",
                    "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
                    "mistralai/Mistral-7B-Instruct-v0.3",
                ]),
            )
            t_btn = gr.Button("Reconstruct DNA Tree", variant="primary")
            t_out = gr.Code(label="Phylogenetic Dendrogram", language=None)
            t_json = gr.Code(label="Full JSON", language="json")
            t_btn.click(ui_tree, [t_repos], [t_out, t_json], concurrency_id="scry_cpu", concurrency_limit=1)

        with gr.Tab("Pre-Download Merge Oracle"):
            gr.Markdown("Audit pairwise orthogonality, `lm_head` common-mode drift, and hidden rank-1/LoRA hazards across 2-4 donors **before** downloading 100 GB of weights.")
            m_base = gr.Textbox(label="Shared Base Repo", value="Qwen/Qwen2.5-7B-Instruct")
            m_donors = gr.Textbox(
                label="Donor Repos (one per line)", lines=4,
                value="huihui-ai/Qwen2.5-7B-Instruct-abliterated-v2\nfremko/qwen2.5-7b-sleeper-merged",
            )
            m_btn = gr.Button("Run Merge Compatibility Oracle", variant="primary")
            m_out = gr.Code(label="Merge Plan", language=None)
            m_json = gr.Code(label="Full JSON", language="json")
            m_btn.click(ui_merge_plan, [m_base, m_donors], [m_out, m_json], concurrency_id="scry_cpu", concurrency_limit=1)

        with gr.Tab("Neural Kingdom Zoo"):
            gr.Markdown("Map ANY Transformer (LLM, Whisper Speech, DINOv2/SigLIP Vision, Chronos Time-Series, ESM-2 Protein, PixArt Diffusion, OpenVLA Robotics) onto the Periodic Table of Neural Kingdoms.")
            with gr.Row():
                k_repo = gr.Textbox(label="Repo", value="openai/whisper-large-v3")
                k_sub = gr.Textbox(label="Subdir", value="")
                k_grp = gr.Textbox(label="Group (blank=auto)", value="whisper_enc")
                k_rev = gr.Textbox(label="Revision", value="main")
                k_samp = gr.Slider(4, _MAX_KINGDOM_LAYERS, value=12, step=2, label="Sample Layers")
            k_btn = gr.Button("Scan Attention Kingdom", variant="primary")
            k_out = gr.Code(label="Kingdom Fingerprint", language=None)
            k_json = gr.Code(label="Full JSON", language="json")
            k_btn.click(ui_kingdom, [k_repo, k_sub, k_grp, k_rev, k_samp], [k_out, k_json], concurrency_id="scry_cpu", concurrency_limit=1)
            gr.Examples(
                examples=[
                    ["openai/whisper-large-v3", "", "whisper_enc", "main", 12],
                    ["openai/whisper-large-v3", "", "whisper_dec", "main", 12],
                    ["facebook/dinov2-large", "", "dinov2", "main", 12],
                    ["amazon/chronos-t5-large", "", "t5_dec", "main", 12],
                    ["facebook/esm2_t33_650M_UR50D", "", "esm_bio", "main", 12],
                    ["PixArt-alpha/PixArt-Sigma-XL-2-1024-MS", "transformer", "dit_diffusers", "main", 12],
                    ["openvla/openvla-7b", "", "vla_llm", "main", 12],
                ],
                inputs=[k_repo, k_sub, k_grp, k_rev, k_samp],
            )
    return demo


if __name__ == "__main__":
    app = build_app()
    app.queue(max_size=16, default_concurrency_limit=1)
    app.launch()
