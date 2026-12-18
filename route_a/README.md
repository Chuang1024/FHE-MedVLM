# Route A · Lingshu-32B

[给 dsh 的服务器任务书](DSH.md) · [Official checkpoint](https://huggingface.co/lingshu-medical-mllm/Lingshu-32B) · [Perseus](https://github.com/gladia-research-group/perseus/tree/fdf599841c78d27ac921aef655f67bef02f6ff79) · [CKKStream](https://arxiv.org/abs/2612.19702)

Two independent CKKS tests use public weights from the original checkpoint.
They exercise weight streaming and encrypted linear algebra. The remaining
vision blocks, merger, decoder blocks, KV cache and generation are open work.
No attribute heads or prompts derived from labels are involved.

| Test | Encrypted input | Public operator | Full output |
|---|---|---|---|
| `patch` | Four patches of a deterministic 28×28 RGB image | `visual.patch_embed.proj` | 4 × 1280 |
| `k0` | One synthetic hidden vector or a saved reference vector | `model.layers.0.self_attn.k_proj` with bias | 1 × 1024 |

The client and evaluator run in separate local processes. The client generates
keys, encrypts, decrypts **test outputs** and checks accuracy. The evaluator
gets evaluation material, public weights and ciphertexts. This is a local
correctness harness. Both processes share an OS account and filesystem.
Use synthetic data only. Sizes are public. Unused slots can contain partial
sums, and diagnostic ciphertexts are large. A deployed pipeline must keep
intermediate tensors encrypted on the server and isolate the client.

## GPU on the PRO 6000

Use Linux, Blackwell `sm_120`, CUDA toolkit 13.2, rustup and uv as specified
by [upstream](https://github.com/gladia-research-group/perseus/tree/fdf599841c78d27ac921aef655f67bef02f6ff79#0-install).
Start in the FHE-MedVLM root. Use a new scratch directory outside Git.

```bash
export WORK="$HOME/medveil-a32"
export PERSEUS_DIR="$WORK/perseus" STORE_DIR="$WORK/weights"
export CUDA_HOME=/usr/local/cuda-13.2
export PATH="$CUDA_HOME/bin:$PATH"
mkdir -p "$WORK"
git clone https://github.com/gladia-research-group/perseus.git "$PERSEUS_DIR"
(
  cd "$PERSEUS_DIR" &&
  git checkout --detach fdf599841c78d27ac921aef655f67bef02f6ff79 &&
  uv venv --python 3.12 .venv &&
  uv pip install --python .venv/bin/python -e '.[hf,examples,dev]' &&
  .venv/bin/maturin develop --release
)
# Set SOURCE to a local checkpoint directory if available.
# export SOURCE=/absolute/path/to/Lingshu-32B
bash route_a/run.sh
FULL=1 bash route_a/run.sh
```

The default runs the first 16 channels of both projections in all three
modes. `FULL=1` covers both complete projections on the same small inputs.
Each case uses a fresh session. A GPU error stops the script. No CPU fallback.
The GPU backend and both full projections were validated on an RTX PRO 6000
(Blackwell, sm_120, CUDA 13.2, Perseus `fdf59984`) on 2026-12-18: all six
`FULL=1` cases passed (`ckks_error` max ≤ 4.9e-12 for patch and ≤ 3.4e-12 for
k0; `quant_error` unchanged).  The full native model was not loaded by this
projection harness.  The block-0 FFN and partial encrypted-image experiments
(patch → window permutation → norm1 → QKV → 2-D RoPE → QKᵀ window scores)
that continue from this baseline live in `experiments/adaptive_column_fhe/`
(see its README and HANDOFF).

## CPU verification

Ubuntu 22.04 x86-64, Python 3.10, libgomp1 and the root requirements.
The script reads the official ModelScope index and two byte ranges plus
shard headers. The BF16 tensor payloads total 13,498,368 bytes. It checks
both SHA-256 digests and rejects servers that ignore byte ranges. `SOURCE=hf`
selects Hugging Face. If access fails, use an official local checkpoint.
Use a fresh `STORE_DIR` to change sources. Existing BF16 data is rechecked.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v route_a.test_route_a
export STORE_DIR="$HOME/medveil-a32/weights"
BACKEND=openfhe FULL=1 bash route_a/run.sh
# In an environment with torch, check Conv3d and Linear independently.
python -m route_a.check --store "$STORE_DIR"
```

For an individual case after the cache is built, use the appropriate Python
environment and change `--backend` to `perseus` for the GPU.

```bash
python -m route_a.demo --backend openfhe --store "$STORE_DIR" \
  --stage patch --mode coeff16 --side 56 --patches 4 --channels 32
```

## How to read the runs

- `bf16` reads raw BF16 rows, expands them to floats and uses full-precision
  dot products as the reference. `int8` uses symmetric per-row codes and
  FP32 scales. The K bias stays in its original precision.
- `coeff16` starts from BF16, converts public slot tiles to real CKKS
  polynomials, rounds to signed 16-bit coefficients with a power-of-two
  scale per polynomial, and streams the file via mmap. The Perseus adapter
  expands one tile to normalized float64 coefficients for `mult_coeff_sum`.
  The CPU verifier reconstructs slots and re-encodes through OpenFHE.
  This implements the pre-RNS storage idea from CKKStream. Device-side
  int16 expansion, overlapped I/O, BSGS and nonlinear fitting remain open.
  The stream can exceed the raw BF16 file. The relevant memory comparison
  is against expanded level-specific RNS plaintexts.
- A still frame is repeated twice in the native temporal convolution. Folding
  the public kernels leaves 588 entries per patch. K uses five 1024-wide
  chunks. Encrypted products are added before ten rotate-and-add steps.
  Only slot 0 in each 1024-slot lane is an output. These test layouts
  prioritize verification over communication efficiency.
- `quant_error` compares the selected plaintext path to the raw-weight
  reference. `ckks_error` compares decrypted values to the selected path.
  `total_error` compares decrypted values to the raw-weight reference.
  The CKKS check fails on non-finite values or if any absolute error
  exceeds `1e-4 + 1e-4 * abs(target)`. This threshold applies to arithmetic only.
- `setup_s` includes process startup, keys and coefficient preparation.
  `online_s` includes client encryption, local IPC, evaluation and decryption.
  `tile_compute_export_s` includes reading tiles, computation and ciphertext
  serialization. Byte counts exclude keys. These are local diagnostics.

### Local verification

One CPU OpenFHE run per case, 4096 slots, seed 321 for synthetic inputs.
All six full projections passed. CKKS randomness changes individual errors.
The default 28×28 fixture deliberately skips model resizing. The native
reference uses 224×224. These figures measure neither medical quality nor
GPU speed.

| Stage | Public weights | Quantization RMSE | CKKS max absolute error |
|---|---|---:|---:|
| patch | bf16 | 0 | 2.82e-10 |
| patch | coeff16 | 2.84e-5 | 2.40e-10 |
| patch | int8 | 6.17e-3 | 2.21e-10 |
| k0 | bf16 | 0 | 7.19e-10 |
| k0 | coeff16 | 1.01e-4 | 7.06e-10 |
| k0 | int8 | 2.06e-2 | 7.15e-10 |

The coefficient files were 5,243,520 and 20,974,080 bytes respectively.
The client received 672,672,000 and 134,534,400 ciphertext bytes per full
case. Keep these values separate from any eventual end-to-end wire cost.
See [DSH.md](DSH.md) for the native oracle and GPU milestones.
