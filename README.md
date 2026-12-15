# MedVeil

Single-server homomorphic inference for a small vision-language model.
A shared encoder produces 16 pooled visual tokens and two attribute tokens.
The decoder combines them with eight text positions to predict 32 next-token scores.

The [plaintext experiment](plaintext/README.md) pairs a pretrained ViT with
Qwen on three visual attributes. It has separate dependencies and does not
use encryption.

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
