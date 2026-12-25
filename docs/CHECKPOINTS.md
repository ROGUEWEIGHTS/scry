# Checkpoint differences

[Open the offline Exp4 heatmap](../runs/2026-12-22-xray-checkpoints/index.html) ·
[Inspect the JSON](../runs/2026-12-22-xray-checkpoints/report.json)

Filter structure rows by `composition`. Compare the intact panel accuracy with
`L3 MLP loss`, then select **Change from previous**. In this one early-freeze
GQA run, from step 3900 to 4500, intact composition panel accuracy rose from
27.5% to 73.75%. The cost of zeroing the last MLP rose from 27.5 to 72.5
percentage points. The training trajectory uses a different evaluation set.
The saved steps bracket a change. They cannot establish when or why it started.

For paired compression measurements and workspace replay, see the
[information flow toolkit](../information_flow/README.md).

## Run from toolkit/

Use fresh output paths. The first command reads existing intervention records
without loading a model. Reserve the sole compute slot and follow the corpus
preflight before running the weight comparisons.

```sh
run=../runs/2026-12-22-exp4-depth-ordering/20261221-gqa_4to1-early_mlp_freeze
out=$(mktemp -d)
uv run --project ~/Projects/LLMs python xray_cli.py --checkpoints "$run/trajectory.jsonl" \
  --exp4-audits --out "$out/report.json" --heatmap "$out/index.html"
uv run --project ~/Projects/LLMs python xray_cli.py --checkpoints "$run/trajectory.jsonl" \
  --include-mlp --out "$out/weights.json" --heatmap "$out/weights.html"
uv run --project ~/Projects/LLMs python xray_cli.py --checkpoints base="$BASE" tuned="$TUNED" \
  --include-mlp --out "$out/pair.json" --heatmap "$out/pair.html"
uv run --project ~/Projects/LLMs python -B -m unittest test_checkpoint_diff
```

- Pass two or more unique `LABEL=PATH` arguments in comparison order.
  Use local X-ray HF directories (floating-point safetensors) or corpus
  decoder NPZs with JSON config and `layers.i.{q,k,v,o}.weight`. Use merged
  LoRAs or dequantized exports. Packed weights and adapter-only files are
  unsupported. Check common ancestry and residual, layer and head coordinates.
  Layout equality cannot establish semantic correspondence. HF paths are
  recorded without a content digest. Prefer immutable snapshots.
- Alternatively supply one corpus trajectory. Rows with SHA-256 identify
  saved steps. Require increasing steps and consistent accuracy keys. Weight
  mode checks each sibling `STEP.npz` against its digest. Exp4 crossed value
  groups, Exp5 explicit value maps and Exp6 tapered widths are supported.
  Treat omitted steps as unobserved. No interpolation or onset threshold.
- `--exp4-audits` uses only the matching `audit-STEP.npz` files. Step zero
  has no intervention record and is excluded. The stored checkpoint digest
  must match the trajectory and panel labels must agree across steps.
  This checks provenance fields without rehashing the weights. Use only
  [Exp4's panel order and split](../exp4_depth_ordering/protocol.md).
  Pool both members of the last 20 pairs per panel, averaging the two
  lookup panels and two composition panels separately. Loss is intact
  accuracy minus edited accuracy. Positive values indicate damage. Wire
  swaps exchange the top four O write directions between paired inputs.
  Random swaps supply a control. Alignment is 8 times the squared Frobenius
  overlap of the leading four O write and next K read directions. MLP
  neuron scores multiply gate, up and down vector norms at each neuron.

## Reading the weight comparison

Each `xray.checkpoints.v1` series holds values in input order and signed
differences from the first and preceding values. Undefined comparisons
are null. A delta on a cosine row measures change in that similarity.
For direct retention between neighbors read **Measurement** on a
`cosine vs previous` row. Color scales independently per row.

- Use 24 fixed Gaussian probes per family, independent for QK, OV and MLP,
  plus a shared Gaussian output projection (seed 2026). Each head sketches
  QᵀK and OV at lag zero. Optional dense MLP sketches evaluate
  down(SiLU(gate(x)) × up(x)). RMS measures projected response magnitude.
  Cosine measures signed pattern retention. Check both, since a rescaling
  alone can leave cosine unchanged. Repeat with a different `--seed`.
- To suppress cancellation noise, treat a head or MLP response as zero
  when its Frobenius norm is at most 1e−12 times the sum of the norms
  of its rank-one channel contributions. This can mask very weak responses.
  Reciprocal channel scaling preserves the bound. Null responses have
  undefined cosine and overlap.
- Pool each layer's head responses with independent random signs per head
  and probe, fixed across snapshots. Effective rank is the participation
  ratio of squared singular values of this image, bounded by 24. For images
  X and Y, overlap is D ‖XᵀY‖² / (‖X‖² ‖Y‖²), with isotropic reference one.
  Bus rows compare earlier OV writes with later QK query directions. Same-layer
  rows compare OV and MLP writes. These sampled overlaps differ from the
  regular scanner's team-selected bus scores.
- The scan streams full-attention layers, retaining compact signatures for
  initial and previous snapshots and the current snapshot's pooled writers.
  It skips recurrent layers, embeddings, output heads, normalization,
  biases, attention patterns, rotary phases and output gates. Synthetic
  probes can miss task-specific changes. Validate proposed mechanisms with
  interventions and controls before assigning roles such as retrieval or addition.
