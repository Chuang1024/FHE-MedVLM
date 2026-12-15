"""Score exact three-attribute Chinese descriptions on a third test subset."""
import argparse
import json
from pathlib import Path
import re

import torch

from .bridge import Bridge, CONCEPTS, load_llm
from .heads import load, restore
from .isic import TASKS

REQUEST = "只按此格式输出，不要多写任何字：面积大或小，亮度高或低，重心在左或右。每项只选一个。"


def sentence(bits):
    area, luma, side = [CONCEPTS[key][1][int(bit)] for key, bit in zip(TASKS, bits, strict=True)]
    return f"面积{area}，亮度{luma}，重心在{side}。"


def parse(description):
    """Exploratory rescore accepting full and abbreviated three-value responses."""
    match = re.fullmatch(r"(?:面积)?([大小])，(?:亮度)?([高低])，(?:重心在)?([左右])。?",
                         description.strip())
    return match.groups() if match else None


def evaluate(pairs):
    return dict(n=len(pairs), direct_exact=sum(g == d for g, d, _ in pairs),
                generated_exact=sum(g == s for g, _, s in pairs),
                matches_direct=sum(d == s for _, d, s in pairs),
                generated_values=sum(parse(g) == parse(s) for g, _, s in pairs),
                matches_direct_values=sum(parse(d) == parse(s) for _, d, s in pairs),
                unparsed=sum(parse(s) is None for _, _, s in pairs))


@torch.inference_mode()
def run(root, device):
    test = load(root, "Test")
    idx = torch.randperm(len(test["ids"]), generator=torch.Generator().manual_seed(2026))[96:128]
    cells, attrs = restore(root)(test["x"][idx])
    bridge = Bridge(*load_llm(device))
    gold = [sentence(row) for row in test["y"][idx]]
    direct = [sentence(row) for row in attrs >= 0]
    generated = []
    for c, a in zip(cells.split(8), attrs.split(8), strict=True):
        generated.extend(bridge.describe(c, a, REQUEST))
    pairs = list(zip(gold, direct, generated, strict=True))
    stats = evaluate(pairs)
    print(stats)
    (root / "generation.json").write_text(json.dumps(
        dict(stats=stats, gold_direct_generated=pairs), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(6)
    run(args.root, args.device)
