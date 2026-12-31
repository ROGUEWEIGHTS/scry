# Static and visit-level scans for looped models

`scry --loop` inspects recurrent/looped Transformer checkpoints (including `RogueWeights/Loom-Core-150M-v1` and `Loom-Core-350M-v1.2`–`v1.6` FP32/GeoQ4, `jm2787/GLM5.4-5B-1130`, and `Goodfire/Inkling-2-Mini*`) statically on CPU from safetensors weights, and optionally records per-visit activations via MLX when `--token-ids` is supplied (GLM/Inkling).

## Loom-Core (`LoomVResLoop` v1.1–v1.6) checkpoints

Pure-CPU `--loop` auto-detects both full-FP32 (`weights_LoomVResLoop*.safetensors`) and `GeoQ4` (`config_geoq4.json` + `weights_geoq4.safetensors`) bundles across `LoomVResLoopPlus` (`150M-v1`), `LoomVResLoopV12` (`350M-v1.2` Cartan–Dieudonné Householder), and `v1.3`–`v1.6` (`SO(2)` / `AsymRad` + `Memory B`) without MLX or a GPU. It unpacks core attention operators in FP64 and runs a static linearized operator audit (distinct from nonlinear token-level adaptive halting), emitting:
- **Resolvent holomorphy** (`spectral_radius`, `pole_margin = 1 - rho`, Kreiss lower bound, dynamical zeta)
- **Full-depth Euler log-det spectrum** (`bottleneck_layers`, per-layer effective rank & log-volume)
- **Canonical loop height** (`estimated_gamma`, `canonical_height_cv`, `recommended_halt_step`)
- **Cartan–Householder & `V0` Split-RAM geometry** (`cartan_householder`, `v0_split_ram` on `v1.2`+)

For noncommutative recurrence geometry and 2D `(layer, pass)` knockout sensitivity on any looped or standard HF checkpoint, also see `scry --recurrence`:

```sh
scry --loop --model-dir /path/to/Loom-Core-350M-v1.6 --out /tmp/loom_core_loop.json
scry --recurrence --model-dir /path/to/Loom-Core-350M-v1.6 --window-size 4 --out /tmp/loom_recurrence.json
```

## Quickstart

Static scans require only `numpy`, `scipy`, and `safetensors` (`pip install -e .`). Token-level visit traces require the optional MLX stack (`pip install -e ".[mlx]"`); GLM-5.4 `--token-ids` replay additionally requires an external `glm54_mlx` model adapter on `PYTHONPATH`.

```sh
MODEL=/path/to/local/GLM5.4-5B-1130
IDS=/path/to/token_ids.json   # JSON list of 1..4096 unpadded token IDs

# Run the pure-CPU looped-model unit tests
python -m unittest tests/test_loop.py

# Static CPU weight scan
scry --loop --model-dir "$MODEL" --out /tmp/glm-core.json

# Optional per-visit MLX activation trace
scry --loop --model-dir "$MODEL" --token-ids "$IDS" --out /tmp/glm-visits.json
```

## Interpreting GLM looped reports

Physical layers are `0–5` with visit schedule `0, 1, 2, 3, 4, 3, 4, 5`:

- Both modes report the cosine between the two raw gate vectors; actual gates
  also depend on normalization, bias, and the input to each visit.
- Without tokens, `loop_scan.py` streams 128 output rows at a time and decodes
  E4M3FN with FP32 block scales. Frobenius norms are indexed by group then
  part. Routed `w13` has one row per expert and columns for gate and up; MLA
  factors remain separate because Q and KV paths include intermediate
  normalization.
- With a JSON array of 1–4096 unpadded IDs, `loop_trace.py` runs MLX in chunks
  of 64 and records scalar measurements per position in visit order. Layer
  attention and MLP norms/cosines compare branch outputs before gating;
  `gated_update` compares the actual whole-core exit minus its anchor for each
  pass.
- `global_mass` is mean second-visit attention probability on the first visit's
  keys, averaged across heads after joint softmax. Mass alone cannot establish
  a causal contribution. Because traces embed input IDs, treat trace JSONs with
  the same sensitivity as the input prompt.

## Inkling Mini / QK-Neurons checkpoints

Static scans read ModelOpt NVFP4 safetensors directly on CPU with NumPy. Token
replay requires an Inkling-compatible `mlx_lm` installation on `PYTHONPATH`.
The adapter covers text inference and skips vision and MTP heads.

```sh
MODEL=/path/to/local/Inkling-2-Mini
IDS=/path/to/token_ids.json

python -m unittest tests/test_inkling.py tests/test_inkling_qk.py
scry --model-dir "$MODEL" --loop --out /tmp/inkling-core.json
scry --model-dir "$MODEL" --loop --token-ids "$IDS" --out /tmp/inkling-visits.json
```

The Inkling schedule runs layers `0–5` once, `6–17` three times, and `18–23`
once. Each new core pass restarts from the prelude with messages drawn from the
preceding pass. Static reports cover `Q/K/V/O`, router, expert tensors (`w13`
separating alternating gate and up rows), and controller query/down/gain/forget
norms and gain–forget cosine. For `Goodfire/Inkling-2-Mini-QK-Neurons`, `scry`
also supports static QK dictionary/coupling/gate-axis scans and asymmetric
pairwise QK routing decomposition.

With `--token-ids` (1–4096 unpadded text IDs), each token records per-layer
visit pairs (`1-2`, `1-3`, `2-3`) for branch norms, cosines, expert IDs, and
top-8 overlap, plus incoming `messages` (`q`, `k`, `v`, `mlp`) for visits 2 and
3 using the mixed state `(1 - forget) * state + gain * message`. Start with
short prompts, as per-token JSON grows linearly with sequence length.
