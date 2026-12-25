# X-ray for looped models

2026-12-23 · First adapter for jm2787/GLM5.4-5B-1130. The physical layers are
0–5 and execution visits 0, 1, 2, 3, 4, 3, 4, 5. Read the [MLX port notes](../glm54_mlx/README.md)
for numerical limits. Inkling Mini uses the separate adapter below.

## Run

Run with the `scry` CLI (or `python -m scry`) in your Python environment.
Check memory, swap, servers and the compute slot before either real scan per AGENTS.md.
Use fresh output paths. Run scans separately.

```sh
MODEL="$HOME/.cache/huggingface/hub/models--jm2787--GLM5.4-5B-1130/snapshots/8c2df57d8bf711be80a57ec8846107ff33164476"
uv run --project ~/Projects/LLMs python -m unittest test_loop
uv run --project ~/Projects/LLMs python xray_cli.py --loop --model-dir "$MODEL" \
  --out /tmp/glm-core.json
uv run --project ~/Projects/LLMs python xray_cli.py --loop --model-dir "$MODEL" \
  --token-ids ../runs/2026-12-23-xray-loops/ids.json --out /tmp/glm-visits.json
```

## Interpret the GLM reports

- Both modes report the cosine between the two raw gate vectors. Actual gates
  also depend on normalization, bias and the input to each visit.
- Without tokens, loop_scan.py reads 128 output rows at a time and decodes
  E4M3FN with FP32 block scales. Frobenius norms are indexed by group then
  part. Dense matrices have a single group and part. Routed w13 has one row
  per expert and columns for gate and up. MLA factors stay separate because
  Q and KV paths include intermediate normalization. Norms depend on basis.
- With a JSON array of 1–4096 unpadded IDs, loop_trace.py runs MLX in chunks
  of 64 and stores scalar measurements per position. Pairs are in visit order.
  Layer attention and MLP norms and cosines compare branch outputs before
  gating. gated_update compares the actual whole-core exit minus its anchor
  for each pass. Zero-vector cosine is null. The shared expert contributes to
  the MLP output but is excluded from the top-eight overlap count.
- global_mass is mean second-visit attention probability on the first visit's
  keys, averaged across heads after the joint softmax. Overlapping positions
  occur in both banks. Mass alone cannot establish a causal contribution.
  The trace includes input IDs, so treat the report like the original prompt.

## Validation and backlog

- [x] 2026-12-23 · Reject incompatible GLM RoPE, routing and packed layouts before tensor reads. Verify Inkling fixtures against the checkpoint schedule and require complete per-token observer coverage. Run `python -m unittest test_loop_validation` with the root environment.

- [x] 2026-12-23 · [Static scan and paired replay](../runs/2026-12-23-xray-loops/README.md).
- [x] 2026-12-23 · [Inkling Mini and Mini-Base validation](../runs/2026-12-23-xray-inkling/README.md).
- [x] 2026-12-24 · Added Goodfire `Inkling-2-Mini-QK-Neurons` support (`inkling_qk_math.py`, `inkling_scan.py`, `inkling_trace.py`, `verify_inkling.py`, `test_inkling_qk.py`): MLX `QKNeuronProjection` installation, per-pass sparse Q/K firing and cross-pass Jaccard overlap, static QK dictionary/coupling/gate-axis scans, and asymmetric pairwise QK routing decomposition.
- [ ] Run real-model verification (`verify_inkling.py`) and Exp 13/14B paired replay on `Goodfire/Inkling-2-Mini-QK-Neurons` when the compute slot is open.
- [ ] Compare matched perturbations and verify alignment against CUDA traces.

## Inkling Mini and Mini-Base

Use the original ModelOpt NVFP4 safetensors. Token replay uses the existing
MLX-LM fork in ~/Projects/worktrees/mlx-lm-inkling-2-mini or an Inkling-capable
mlx_lm on PYTHONPATH. Static scans only need NumPy and the toolkit reader.
The adapter covers text inference. It skips vision and MTP. Apply the same
preflight and single-job rules as above, including before verification.

```sh
MODEL=/path/to/Inkling-2-Mini
IDS=../runs/2026-12-23-xray-inkling/ids.json
uv run --project ~/Projects/LLMs python -m unittest test_inkling
uv run --project ~/Projects/LLMs python xray_cli.py --model-dir "$MODEL" --loop --out /tmp/inkling-core.json
uv run --project ~/Projects/LLMs python xray_cli.py --model-dir "$MODEL" --loop --token-ids "$IDS" --out /tmp/inkling-visits.json
uv run --project ~/Projects/LLMs python verify_inkling.py "$MODEL" /tmp/inkling-core.json "$IDS"
```

The schedule runs layers 0–5 once, 6–17 three times, then 18–23 once.
Each new core pass restarts from the prelude with messages drawn from the
preceding pass. Static reports include Q/K/V/O, the router and the two
expert tensors for each core layer. The w13 norms separate alternating gate
and up rows. Controllers include raw query, down, gain and forget weight
norms and cosine between gain and forget matrices.

Use a JSON list of 1–4096 unpadded text IDs from the corresponding tokenizer.
Each token has a layers map keyed by physical layer. Within a layer, pairs
1-2, 1-3 and 2-3 report the post-convolution attention and MLP branch
norms, cosines, expert IDs and top-eight overlap. Expert order is unspecified.
The messages map groups q, k, v and mlp by receiving visit 2 or 3. Each
entry reports the incoming message norm, the norm of the change from mixing,
and signed channel means of the two tanh gates. The mixed state is
`(1 - forget) * state + gain * message`. Signed means can cancel.
No GLM global KV mass or scalar whole-core gate is assigned to Inkling.
Use short prompts first since detailed JSON grows with every token.
