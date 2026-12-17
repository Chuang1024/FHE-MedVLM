# MedVeil

**[Route A · Lingshu-32B](route_a/README.md)** tests two independent encrypted
projections from the original checkpoint with streamed public weights.
See the [PRO 6000 task for dsh](route_a/DSH.md) for the path to end-to-end
generation and the remaining work.

## Earlier prototypes

Single-server homomorphic inference for a small vision-language model.
A shared encoder produces 16 pooled visual tokens and two attribute tokens.
The decoder combines them with eight text positions to predict 32 next-token scores.

The [plaintext experiment](plaintext/README.md) pairs a pretrained ViT with
Qwen on three visual attributes. It has separate dependencies and does not
use encryption.

A separate, self-contained MedVeil P1 plaintext fallback lives in
[`plaintext/medveil_p1/`](plaintext/medveil_p1/README.md): Lingshu-7B Q/I/C/S/U
controls on ISIC 2016 with mask-derived proxy attributes (the DDI main
experiment is blocked by gated data access; this is not the expert-attribute
main study). See its [RESULTS.md](plaintext/medveil_p1/RESULTS.md) for the
aggregate report and [DATA_AUDIT.md](plaintext/medveil_p1/DATA_AUDIT.md) for the
audit summary.

## Run the CKKS demo

Ubuntu 22.04 x86-64, Python 3.10, and `libgomp1` are required for the pinned OpenFHE wheel.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest
OMP_NUM_THREADS=4 python demo.py --width 8
OMP_NUM_THREADS=4 python demo.py --width 16
```

The client sends encrypted patches and text embeddings to a separate local
process. The evaluator uses leveled CKKS and returns one ciphertext. Only
the client decrypts it and checks all 64 slots against a NumPy reference
with an absolute tolerance of `1e-4`.

This prototype uses public random weights and synthetic inputs. It tests a
single forward pass without bootstrapping or clinical prediction.
