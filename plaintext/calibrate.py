"""Learn question-specific binary readouts on frozen Qwen states, with no test fitting."""
import argparse
import json
from pathlib import Path

import torch

from .bridge import Bridge, QUESTIONS, load_llm
from .heads import load, metrics, restore
from .study import with_joint


def probe(states, labels):
    """Class-balanced ridge readout with an unpenalized intercept, in the dual."""
    y = labels.float() * 2 - 1
    if y.unique().numel() < 2:
        raise ValueError("both classes are needed")
    mean = (states[y > 0].mean(0) + states[y < 0].mean(0)) / 2
    x = states - mean
    gram = x @ x.T
    penalty = gram.diag().mean().clamp_min(1e-6) * 0.1
    diagonal = torch.where(y > 0, (y > 0).sum(), (y < 0).sum()) * (2 / len(y))
    weight = x.T @ torch.linalg.solve(gram + torch.diag(diagonal * penalty), y)
    return torch.stack((mean, weight))


def classify(states, params):
    mean, weight = params
    return (states - mean) @ weight >= 0


@torch.inference_mode()
def run(root, batch, device):
    train, test = load(root, "Training"), load(root, "Test")
    if set(train["ids"]) & set(test["ids"]):
        raise ValueError("overlapping image IDs")
    model, reader = restore(root), Bridge(*load_llm(device))
    # Six training grids crossed with all three-bit combinations. Teach the
    # decoder to read evidence, without requesting additional human labels.
    idx = torch.randperm(len(train["ids"]), generator=torch.Generator().manual_seed(9))[:6]
    train_cells = model(train["x"][idx])[0].repeat_interleave(8, dim=0)
    codes = torch.cartesian_prod(*[torch.tensor([-1., 1.])] * 3)
    train_attrs = (codes[None] * torch.tensor([1., 2., 3., 4., 5., 6.])[:, None, None]).reshape(-1, 3)
    labels = with_joint(train_attrs > 0)
    # Keep the 32 discovery images out of this follow-up.
    idx = torch.randperm(len(test["ids"]), generator=torch.Generator().manual_seed(2026))[32:96]
    cells, attrs = model(test["x"][idx])
    truth, direct = with_joint(test["y"][idx]), with_joint(attrs >= 0)

    def states(c, a, key):
        return torch.cat([reader.state(g, v, key).float().cpu()
                          for g, v in zip(c.split(batch), a.split(batch), strict=True)])

    results, params = {}, {}
    for task, (_, words) in QUESTIONS.items():
        h = states(train_cells, train_attrs, task)
        params[task] = probe(h, labels[task])
        h = states(cells, attrs, task)
        choices = reader.choices(words)
        out = reader.lm.get_output_embeddings().weight[choices].cpu()
        raw = (h @ out.T).argmax(1).bool()
        calibrated = classify(h, params[task])
        results[task] = {
            "direct": metrics(direct[task], truth[task]),
            "raw": metrics(raw, truth[task]),
            "probe": metrics(calibrated, truth[task]),
            "probe_swapped": metrics(calibrated.roll(1), truth[task]),
            "probe_matches_direct": int((calibrated == direct[task]).sum()),
        }
        print(task, results[task], flush=True)
    torch.save(params, root / "probes.pt")
    (root / "calibration.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    run(args.root, args.batch, args.device)
