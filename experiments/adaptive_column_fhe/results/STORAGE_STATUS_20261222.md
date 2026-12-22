# Storage / VM status after both instances restarted without GPU (2026-12-22 10:20 local)

## New westb VM (`autodl-container-cvxyhxpra6-cc33243a`)

- Data disk is now **110 GB** (was 50 GB): 35 GB used, **76 GB free** after cleanup.
- Model directory `/root/autodl-tmp/medveil-a32/models/Lingshu-32B/` currently has:
  - shards 1..7 (~32 GB), all meta/config/tokenizer/index;
  - shards 8..14 are missing (the old `/dev/shm` copy was lost when the instance was restarted without GPU; `/dev/shm` is now only 2 GB).
- Cleanup done: removed `/root/autodl-tmp/medveil-a32/downloads/cuda_13.2.0_595.45.04_linux.run` (4.1 GB; CUDA is installed) and the empty upload directory; free space went 72 GB -> 76 GB.
- Remaining shards 8..14 (~30.4 GiB) are being transferred from the CPU node directly to the data disk (not `/dev/shm`):
  - first attempt (sequential): log `/home/user/medveil_fhe/logs/transfer_rest_westb.log`, started 2026-12-22 02:20:21 UTC (10:20 local), observed ~2.3 MB/s;
  - switched to 7 parallel SFTP connections at 02:24:59 UTC: log `/home/user/medveil_fhe/logs/transfer_rest_parallel.log`, all seven shards progressing at ~4 MB/s aggregate (ETA ~2 h);
  - the prior sequential partial shard8 was deleted before the parallel restart.
  - after transfer: expected used ~65 GB, free ~45 GB on the data disk, plus ~21 GB free on the 30 GB overlay.
- This is enough for the full 66.9 GB weights plus the current runs/plan; decoder plan/graph workspace should also fit but must be monitored.
- Do not release/rebuild this instance's data disk until the remaining transfer finishes; best to attach the GPU to the same instance/data disk.

## Old westd VM (`autodl-container-uh8nves9v6-898122fc`)

- Reachable; data disk 50 GB: 29 GB used, 22 GB free.
- `/root/autodl-tmp/medveil-qwen` 7.4 GB (old 32/24/18-block runs ~6 GB + visual weights 1.3 GB).
- `/root/autodl-tmp/medveil-vitgpt2` 21 GB (complete ViT-GPT2 experiment residue; local snapshot already archived).
- No old 32-block plan was found there; the new VM's `qwen_vision_l32_kv1` plan is archived locally and in the new VM plan tar.
- Old runs / ViT-GPT2 residue can be deleted if old-VM space is needed (~27 GB), after which only the old visual cache/configs remain.

## Consequence

Storage is no longer the blocker. The weight transfer is running; after it completes, the remaining work is still the FHE merger + 64-layer Qwen decoder + LM head 152064 implementation and runs, not storage.
