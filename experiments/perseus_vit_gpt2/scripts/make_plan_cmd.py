#!/usr/bin/env python
"""Write our PLAN_CMD.txt from the upstream Whisper encoder/decoder recipe (same Perseus commit)."""
import argparse, os, re, sys
from pathlib import Path

P = Path(os.environ.get("PERSEUS_REPO", "/root/autodl-tmp/medveil-vitgpt2/perseus"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=("encoder", "decoder"))
    ap.add_argument("--graph", required=True)
    ap.add_argument("--configs", required=True)
    ap.add_argument("--out", required=True, help="plan dir under bootstrap_placements (write PLAN_CMD there)")
    ap.add_argument("--mag-safety-steps", default=None)
    ap.add_argument("--entry", default=None, help="LEVEL:DEG override for decoder BLOCKS_ENTRY")
    a = ap.parse_args()
    src = P / "bootstrap_placements" / ("whisper_base_en_500" if a.kind == "encoder" else "whisper_base_en_dec_500") / "PLAN_CMD.txt"
    txt = src.read_text()
    out = []
    for line in txt.splitlines():
        if line.startswith("graph="):
            line = "graph=" + a.graph
        elif line.startswith("configs="):
            line = "configs=" + a.configs
        elif line.startswith("note="):
            continue
        elif line.startswith("recipe="):
            if a.kind == "encoder":
                # the ViT plan's safety list (bootstrap_placements/vit_b16_224): the last block's whole
                # attention at 8, blocks 0..10's softmax at 4.  (PLAN_MAG_SAFETY_STEPS matches step-name prefixes.)
                steps = a.mag_safety_steps or ("blk11.attn:8," + ",".join(f"blk{b}.attn.softmax:4" for b in range(11)))
                line = re.sub(r"PLAN_MAG_SAFETY_STEPS=\S+", "PLAN_MAG_SAFETY_STEPS=" + steps, line)
                line = re.sub(r"PLAN_PCMM_STAMPS=\S+", "PLAN_PCMM_STAMPS=" + a.graph.rstrip("/") + "/pcmm_stamps.json", line)
            else:
                if a.entry:
                    lv, dg = a.entry.split(":")
                    line = re.sub(r"BLOCKS_ENTRY_LEVEL=\S+", "BLOCKS_ENTRY_LEVEL=" + lv, line)
                    line = re.sub(r"BLOCKS_ENTRY_DEG=\S+", "BLOCKS_ENTRY_DEG=" + dg, line)
        elif line.startswith("runtime="):
            if a.kind == "encoder":
                if "PF_NCH=" not in line:
                    line += " PF_NCH=1024"
                line = re.sub(r"PF_LAST_QUERY=\S+", "PF_LAST_QUERY=0", line)
                if "PF_LAST_QUERY=" not in line:
                    line += " PF_LAST_QUERY=0"
            if "CHAIN_PRESET=" not in line:
                line += " CHAIN_PRESET=n32a4"
        out.append(line)
    txt = "\n".join(out) + "\n"
    d = Path(a.out)
    d.mkdir(parents=True, exist_ok=True)
    (d / "PLAN_CMD.txt").write_text(txt)
    print(f"[plan-cmd] wrote {d / 'PLAN_CMD.txt'} (from {src.name})")


if __name__ == "__main__":
    main()
