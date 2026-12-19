"""ViT-GPT-2 on Perseus (ViT-GPT-2 image captioning, nlpconnect/vit-gpt2-image-captioning, revision dc68f91).

``weights.py``: official weights, MLWE/head layouts, float64 encoder/decoder references and cross-cache reference.
``encoder.py`` / ``encoder_runner.py``: the encrypted ViT encoder (12 blocks + final LayerNorm + xkv cross-KV stage).
"""
