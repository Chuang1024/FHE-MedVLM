#!/usr/bin/env python3
"""Fetch selected Lingshu-32B tensors by HTTP Range from an immutable HF revision.

Writes one raw BF16 file per tensor plus a manifest with upstream metadata, local
SHA-256 and exact byte ranges.  Never falls back to a whole-shard download.
"""
import argparse, concurrent.futures, hashlib, json, os, pathlib, sys, time
import requests

HF = "https://hf-mirror.com/lingshu-medical-mllm/Lingshu-32B/resolve/{rev}/"
PINNED_REV = "36b98277cacb60db86f34b75ce0540b1ea35183c"
META_EXPECTED = {
    "config.json": "57495afda8338a0c258253984ff33c1634bcf6ac5709b0922763dc3968d5dc1e",
    "generation_config.json": "11c32bf551cf5cceeca5d418bf0d946cbe18820a45c5a6691b248431e899257f",
    "preprocessor_config.json": "549c158011407dfb750d9ec578047cf76f5bfe365cd0aa069a50137d3f98d9dd",
    "tokenizer_config.json": "1c0e2bd505ba5f4617c8ba29c191a4cd41b49ddf5507485ea33c843dd3934ac5",
    "model.safetensors.index.json": "c4702e2a8542d14a511a510c8972b8696accafcbdb534af79cd93c373ef4a678",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
    "merges.txt": "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
    "chat_template.json": "94174d7176c52a7192f96fc34eb2cf23c7c2059d63cdbfadca1586ba89731fb7",
}
BLOCK0 = [
    "visual.patch_embed.proj.weight",
    "visual.blocks.0.norm1.weight", "visual.blocks.0.norm2.weight",
    "visual.blocks.0.attn.qkv.weight", "visual.blocks.0.attn.qkv.bias",
    "visual.blocks.0.attn.proj.weight", "visual.blocks.0.attn.proj.bias",
    "visual.blocks.0.mlp.gate_proj.weight", "visual.blocks.0.mlp.gate_proj.bias",
    "visual.blocks.0.mlp.up_proj.weight", "visual.blocks.0.mlp.up_proj.bias",
    "visual.blocks.0.mlp.down_proj.weight", "visual.blocks.0.mlp.down_proj.bias",
]

def log(msg):
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)

def get_range(base, shard, start, end, tries=8):
    """Inclusive byte range [start, end]; rejects anything but an exact 206."""
    url = base + shard
    want = end - start + 1
    for attempt in range(tries):
        try:
            h = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
            with requests.get(url, headers=h, timeout=(20, 300), stream=True) as r:
                if r.status_code != 206:
                    raise RuntimeError(f"HTTP {r.status_code}, expected 206")
                cr = r.headers.get("Content-Range", "")
                if not cr.startswith(f"bytes {start}-{end}/"):
                    raise RuntimeError(f"bad Content-Range {cr!r}")
                data = r.content
            if len(data) != want:
                raise RuntimeError(f"short read {len(data)} != {want}")
            return data
        except Exception as e:
            if attempt == tries - 1:
                raise
            log(f"retry {shard} {start}-{end}: {type(e).__name__}: {str(e)[:120]}")
            time.sleep(min(20, 2 + 2 * attempt))

def fetch_header(base, shard):
    head = get_range(base, shard, 0, 7)
    n = int.from_bytes(head, "little")
    if not 2 <= n <= 16_000_000:
        raise RuntimeError(f"bad header length {n}")
    raw = get_range(base, shard, 8, 8 + n - 1)
    return n, json.loads(raw)

def fetch_meta(base, out):
    meta_dir = out / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    got = {}
    for name, want in META_EXPECTED.items():
        dst = meta_dir / name
        data = None
        for attempt in range(6):
            try:
                r = requests.get(base + name, timeout=(20, 120))
                if r.status_code == 200:
                    data = r.content; break
            except Exception:
                pass
            time.sleep(2 + attempt * 2)
        if data is None:
            raise RuntimeError(f"cannot fetch {name}")
        h = hashlib.sha256(data).hexdigest()
        if h != want:
            raise RuntimeError(f"{name} hash {h} != pinned {want}")
        dst.write_bytes(data)
        got[name] = h
        log(f"meta {name} {len(data)}B {h[:12]}")
    return got

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--revision", default=PINNED_REV)
    ap.add_argument("--base", default=None)
    ap.add_argument("--preset", choices=["block0", "visual", "meta"], default="block0")
    ap.add_argument("--names-file", default=None)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--gap", type=int, default=256 * 1024, help="coalesce byte ranges closer than this")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    base = a.base or HF.format(rev=a.revision)
    (out / "tensors").mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {
        "model": "lingshu-medical-mllm/Lingshu-32B", "revision": a.revision,
        "source": base, "metadata": {}, "tensors": {}}
    meta = fetch_meta(base, out)
    manifest["metadata"] = meta
    index = json.loads((out / "meta" / "model.safetensors.index.json").read_text())
    wm = index["weight_map"]
    if a.names_file:
        names = [l.strip() for l in open(a.names_file) if l.strip() and not l.startswith("#")]
    elif a.preset == "block0":
        names = BLOCK0
    elif a.preset == "visual":
        names = sorted(k for k in wm if k.startswith("visual."))
    else:
        names = []
    if not names:
        manifest_path.write_text(json.dumps(manifest, indent=1))
        log("metadata only"); return
    # group by shard; skip tensors already present with recorded local sha
    todo = [n for n in names if not (out / "tensors" / (n + ".bf16")).exists()]
    log(f"requested {len(names)}, missing {len(todo)}")
    by_shard = {}
    for n in todo:
        if n not in wm:
            raise SystemExit(f"unknown tensor {n}")
        by_shard.setdefault(wm[n], []).append(n)

    def handle_shard(shard, shard_names):
        n, header = fetch_header(base, shard)
        base_off = 8 + n
        spans, info = [], {}
        for nme in shard_names:
            e = header[nme]
            d0, d1 = e["data_offsets"]
            spans.append((base_off + d0, base_off + d1))
            info[nme] = {"dtype": e["dtype"], "shape": e["shape"], "shard": shard,
                         "data_offsets": [d0, d1], "file_offsets": [base_off + d0, base_off + d1]}
        spans.sort()
        merged = []
        for s, e in spans:
            if merged and s - merged[-1][1] <= a.gap:
                merged[-1] = (merged[-1][0], max(merged[-1][1], e))
            else:
                merged.append((s, e))
        log(f"{shard}: {len(shard_names)} tensors, {sum(e-s+1 for s,e in spans)}B in {len(merged)} ranges")
        # fetch ranges in parallel, then assemble each tensor from its range
        def dl(span):
            s, e = span
            return span, get_range(base, shard, s, e - 1)
        chunks = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=a.threads) as ex:
            futs = [ex.submit(dl, sp) for sp in merged]
            for f in concurrent.futures.as_completed(futs):
                (s, e), data = f.result()
                chunks[(s, e)] = data
                log(f"  {shard} {s}-{e-1} {len(data)}B")
        for nme in shard_names:
            f0, f1 = info[nme]["file_offsets"]
            data = None
            for (s, e), d in chunks.items():
                if f0 >= s and f1 <= e:
                    data = d[f0 - s:f1 - s]; break
            if data is None:
                raise RuntimeError(f"range not found for {nme}")
            h = hashlib.sha256(data).hexdigest()
            dst = out / "tensors" / (nme + ".bf16")
            tmp = dst.with_suffix(".tmp")
            tmp.write_bytes(data); os.replace(tmp, dst)
            info[nme].update({"bytes": len(data), "sha256": h, "path": "tensors/" + nme + ".bf16"})
            manifest["tensors"][nme] = info[nme]
            log(f"  saved {nme} {len(data)}B {h[:12]}")
        manifest_path.write_text(json.dumps(manifest, indent=1))

    for shard, shard_names in sorted(by_shard.items()):
        handle_shard(shard, shard_names)
    manifest_path.write_text(json.dumps(manifest, indent=1))
    log("DONE")

if __name__ == "__main__":
    main()

