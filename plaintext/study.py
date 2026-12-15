"""Probe the frozen decoder on a reproducible subset of the ISIC test split."""
import argparse
import json
from pathlib import Path

import torch

from .bridge import Bridge, JOINT, QUESTIONS, load_llm
from .heads import load, metrics, restore
from .isic import TASKS


def with_joint(values):
    result = dict(zip(TASKS, values.bool().T, strict=True))
    result[JOINT] = result["area"] & result["luma"]
    return result


@torch.inference_mode()
def run(root, n, batch, device, modes):
    test = load(root, "Test")
    if n < 2 or n > len(test["ids"]):
        raise ValueError("choose 2 to 379 test images")
    idx = torch.randperm(len(test["ids"]), generator=torch.Generator().manual_seed(2026))[:n]
    cells, attrs = restore(root)(test["x"][idx])
    truth, predicted = with_joint(test["y"][idx]), with_joint(attrs >= 0)
    results = {"heads_direct": {k: metrics(predicted[k], truth[k]) for k in QUESTIONS}}
    reader = Bridge(*load_llm(device))
    for mode in modes:
        results[mode] = {}
        for key in QUESTIONS:
            parts = []
            count = 1 if mode == "blank" else n
            for start in range(0, count, batch):
                sl = slice(start, min(start + batch, count))
                choice, free, tokens = reader.answer(cells[sl], attrs[sl], key, mode)
                parts.append(torch.stack((choice, free)))
            pick, first = torch.cat(parts, dim=1).expand(2, n)
            target = truth[key]
            detail = metrics(pick, target)
            detail.update(first_token_correct=int((first == tokens[target.long()]).sum()),
                          matches_heads=int((pick == predicted[key]).sum()),
                          swapped_correct=int((pick.roll(1) == target).sum()),
                          swapped_changes=int((pick.roll(1) != pick).sum()))
            results[mode][key] = detail
            print(mode, key, detail, flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--n", type=int, default=32)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--modes", nargs="+", choices=["blank", "grid", "heads", "full"],
                        default=["blank", "full", "heads", "grid"])
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    report = run(args.root, args.n, args.batch, args.device, args.modes)
    (args.root / "study.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
