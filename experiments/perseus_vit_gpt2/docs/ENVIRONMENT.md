# Environment

The experiment ran on a single **NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB,
sm_120)** in a Linux container with 208 host vCPUs, a 25-core cgroup CPU quota, 120 GiB
cgroup memory, and ~80 GB disk (30 GB root + 50 GB work volume). Driver 595.71.05,
preinstalled CUDA runtime 12.8; the Perseus runtime was built against **CUDA Toolkit 13.2**.

All commands below are the actual ones used (paths abbreviated: `WORK` is the private work
root outside the repository; `REPO` is this repository; `PE` is the Perseus checkout).

## 1. Private workspace (outside the Git repository)

```bash
export WORK=<private work root outside the repository>   # server-specific; not committed
mkdir -p $WORK/{downloads,logs,perseus,FHE-MedVLM,weights,datasets,cache,plans,runs,private,tmp,target}
umask 077
```

Perseus fixed commit: `fdf599841c78d27ac921aef655f67bef02f6ff79` (upstream repository
`https://github.com/gladia-research-group/perseus`; BUSL-1.1, research use).
The Perseus checkout was synced into `$WORK/perseus`; upstream source files are unmodified.

## 2. CUDA 13.2, Rust 1.99.1, Python 3.12, uv

```bash
# CUDA 13.2 toolkit (driver not installed; the host driver 595.71.05 supports it)
curl -L -o $WORK/downloads/cuda_13.2.0_595.45.04_linux.run \
  https://developer.download.nvidia.cn/compute/cuda/13.2.0/local_installers/cuda_13.2.0_595.45.04_linux.run
sh $WORK/downloads/cuda_13.2.0_595.45.04_linux.run --toolkit --silent --override \
  --installpath=/usr/local/cuda-13.2

# Rust 1.99.1 (Perseus rust-toolchain.toml pins 1.99.1)
curl -sSfL https://sh.rustup.rs -o $WORK/downloads/rustup-init.sh
sh $WORK/downloads/rustup-init.sh -y --default-toolchain 1.99.1 --profile minimal --no-modify-path

# uv 0.14.0
curl -sSfL https://astral.sh/uv/install.sh | sh
```

The container had no system pip/PyPI reachability at useful speed to `file.pythonhosted.org`;
PyPI packages were installed through the Tsinghua mirror, and the CPU PyTorch wheel from
`https://download.pytorch.org/whl/cpu`.

```bash
export PATH=$HOME/.local/bin:$HOME/.cargo/bin:$PATH
cd $WORK/perseus
uv venv --python python3.12 .venv
UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple \
  uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu "torch>=2.5"
UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple \
  uv pip install --python .venv/bin/python -e ".[hf,examples,dev]"
```

Actual versions in the venv: Python 3.12.3, torch 2.16.0+cpu, transformers 5.27.1,
safetensors 0.8.0, scipy 1.18.1, numpy 2.5.5, pillow 13.0.0, tokenizers 0.23.3, hydra-core
1.3.8, omegaconf 2.3.1, pytest, mpmath, maturin 1.16.0. Transformers 5.27.1 loads the
official checkpoint and reproduces greedy outputs; 24 legacy `masked_bias` buffers are
reported as unexpected on load and ignored (harmless; outputs match to float32 tolerance).

Build the Perseus CUDA/Rust extension (CPU-only for the planner; GPU kernels for the
runtime). Cargo dependencies were fetched through the rsproxy sparse mirror.

```bash
export CUDA_HOME=/usr/local/cuda-13.2
export PATH=$HOME/.cargo/bin:/usr/local/cuda-13.2/bin:$PATH
export CARGO_HOME=$HOME/.cargo RUSTUP_HOME=$HOME/.rustup
export CARGO_TARGET_DIR=$WORK/target CARGO_PROFILE_RELEASE_DEBUG=0
export CARGO_BUILD_JOBS=32 PC_NVCC_JOBS=8 PERSEUS_CORE_ARCH=120
cd $WORK/perseus && .venv/bin/maturin develop --release
```

The build took ~3 min 12 s. `maturin` warned that `patchelf` is absent; the extension still
imports and runs with `LD_LIBRARY_PATH=/usr/local/cuda-13.2/lib64`. Verification:

```bash
LD_LIBRARY_PATH=/usr/local/cuda-13.2/lib64 CUDA_VISIBLE_DEVICES=0 .venv/bin/python - <<'PY'
import numpy as np
from perseus import _pc
cfg = _pc.Config.preset("n32_gpt2_decode")
keys = _pc.KeySource.generate([1, 2, 4, 8], seed=0)
sess = _pc.Session(cfg, keys, pool=32, pt_slots=8).complete_setup()
fhe = sess.fhe
x = np.zeros(fhe.slots, dtype=np.complex128); x[:16] = np.random.default_rng(0).standard_normal(16)
y = fhe.rotate_and_sum(fhe.square(fhe.encrypt(x, 0)), 1, 16)
print(np.real(fhe.decrypt_slots_complex(y)[0]), np.sum(x.real**2))
sess.close()
PY
# 13.498337254874478 vs 13.498337254874313; session setup 1.01 s; GPU free 89.16 / 94.97 GiB
```

## 3. Official model and data

```bash
# model snapshot revision dc68f91c06a1ba6f15268e5b9c13ae7a7c514084, downloaded through hf-mirror.com
# (huggingface.co was unreachable from the server); SHA-256 verified against the Hub LFS metadata:
# pytorch_model.bin  982,141,993 B  sha256 2605a69b760d0b218c3b5d2069ba070d28f279a16ce4bc87bf019b75a91553e6
# converted model.safetensors 1,136,397,016 B sha256 def53b3ba4e57333463ef83e581fbf94aadcec818bec4373b9db39d5babd6ea8
# decoder.lm_head.weight == decoder.transformer.wte.weight bitwise (tied); 302,959,128 params.
```

`scripts/prepare_data.py` downloaded and froze 48 natural images (32 calibration / 8
validation / 8 test; COCO val2017 mini500 + Places365-val, licenses and hashes in
`data/manifest.json`, manifest sha256 `94ef20f3…`). Raw images are private (`$WORK/datasets`);
no images are committed.

## 4. Perseus security parameters

The plans use Perseus' standard `n32` CKKS chain with the `n32a4` chain preset (lean
alternating 4-prime bootstrap chain; ring degree N=2^16, 2^15 complex slots, 51 primes,
128-bit security target as shipped by Perseus). No security parameter was reduced; the
planner's standard presets (`BTS_LEVEL=28`, `MAX_LEVEL=50`, `CHAIN_PRESET=n32a4`) and the
shipped keyset/rotation machinery were used. The 128-bit claim is Perseus' upstream design
claim; it was not independently audited in this experiment.

## 5. Runtime environment for GPU jobs

```bash
export LD_LIBRARY_PATH=/usr/local/cuda-13.2/lib64
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=$REPO:$WORK/perseus/python
export VITGPT2_MODEL_DIR=$WORK/weights/hf_vit_gpt2_dc68f91
```

The cgroup CPU quota (25 cores) means heavy CPU jobs (capture, magnitude fill, calibration,
planner, compile) must be serialized; concurrent calibration/capture jobs contend and can
slow the fake twin by 2-4x.
