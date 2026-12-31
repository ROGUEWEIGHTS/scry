# Checkpoint differences

`scry --checkpoints` tracks how attention (`QK`/`OV`) and optional MLP weight sketches evolve across two or more model snapshots or across a training trajectory.

> **Choosing a diff tool:** Use **`scry --checkpoints`** (this guide) for multi-snapshot Gaussian-probe trajectory heatmaps, **`scry-watch --diff ckpt_a.safetensors ckpt_b.safetensors`** (`scry.differential_mri`) for exact local two-checkpoint organ/spectral diffs & rollback analysis, and **`scry-audit diff --base A --target B`** for zero-download HTTP-206 remote Hugging Face post-training forensics.

## Usage

Use fresh output paths. Static checkpoint comparisons run on CPU using floating-point safetensors snapshots (or decoder NPZ trajectories with JSON configs).

```sh
out=$(mktemp -d)

# Compare two or more local Hugging Face snapshots in order
scry --checkpoints base="$BASE" tuned="$TUNED" \
  --include-mlp --out "$out/pair.json" --heatmap "$out/pair.html"

# Compare a saved trajectory JSONL with sibling STEP.npz checkpoints
scry --checkpoints "$TRAJECTORY_DIR/trajectory.jsonl" \
  --include-mlp --out "$out/weights.json" --heatmap "$out/weights.html"

# Run the pure-CPU checkpoint diff unit tests
python -m unittest tests/test_checkpoint_diff.py
```

- Pass two or more unique `LABEL=PATH` arguments in comparison order.
  Use local Hugging Face directories (floating-point safetensors) or decoder
  NPZs with JSON config and `layers.i.{q,k,v,o}.weight`. Use merged LoRAs or
  dequantized exports; packed quantized weights and adapter-only files are
  unsupported. Verify common ancestry and matching residual, layer, and head
  coordinates—layout equality alone cannot establish semantic correspondence.
- Alternatively supply a trajectory JSONL whose rows carry SHA-256 digests
  for sibling `STEP.npz` files (increasing steps and consistent accuracy keys).
  Omitted steps are treated as unobserved, with no interpolation or onset
  threshold.

## Reading the weight comparison

Each `scry.checkpoints.v1` series holds values in input order and signed
differences from the first and preceding values. Undefined comparisons are
`null`. A delta on a cosine row measures change in that similarity; for direct
retention between neighbors read **Measurement** on a `cosine vs previous` row.
Color scales independently per row.

- Uses 24 fixed Gaussian probes per family, independent for QK, OV, and MLP,
  plus a shared Gaussian output projection (`--seed 2026` by default). Each
  head sketches $Q^\top K$ and $OV$ at lag zero; optional dense MLP sketches
  evaluate $\mathrm{down}(\mathrm{SiLU}(\mathrm{gate}(x)) \odot \mathrm{up}(x))$.
  RMS measures projected response magnitude and cosine measures signed pattern
  retention—check both, since rescaling alone can leave cosine unchanged, and
  repeat with a different `--seed`.
- To suppress cancellation noise, a head or MLP response is treated as zero
  when its Frobenius norm is at most $10^{-12}$ times the sum of the norms of
  its rank-one channel contributions. Reciprocal channel scaling preserves the
  bound; null responses yield undefined cosine and overlap.
- Head responses are pooled per layer with independent random signs per head
  and probe, fixed across snapshots. Effective rank is the participation ratio
  of squared singular values of this image (bounded by 24). For images $X$ and
  $Y$, overlap is $D \|X^\top Y\|_F^2 / (\|X\|_F^2 \|Y\|_F^2)$, with isotropic
  reference $1$.
- The scan streams full-attention layers, retaining compact signatures for
  initial and previous snapshots and the current snapshot's pooled writers. It
  skips recurrent layers, embeddings, output heads, normalization, biases,
  attention patterns, rotary phases, and output gates. Synthetic probes can
  miss task-specific changes; always validate proposed mechanisms with matched
  causal interventions and controls.
