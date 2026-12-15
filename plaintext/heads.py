"""Learn shared spatial features, soft grid occupancy and binary attributes."""
import argparse
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .isic import REVISION, TASKS


class Evidence(nn.Module):
    def __init__(self, width, tasks):
        super().__init__()
        self.register_buffer("mean", torch.zeros(1, 17, width))
        self.register_buffer("std", torch.ones(1, 17, width))
        self.local = nn.Sequential(nn.Linear(width, 32), nn.GELU())
        self.occupancy = nn.Linear(32, 1)
        self.global_proj = nn.Linear(width, 32)
        self.drop = nn.Dropout(0.30)
        self.heads = nn.ModuleDict({name: nn.Linear(17 * 32, 1) for name in tasks})

    def forward(self, x):
        z = (x - self.mean) / self.std
        grid = self.local(z[:, :16])
        cells = self.occupancy(grid).squeeze(-1)
        shared = self.drop(torch.cat((grid.flatten(1), self.global_proj(z[:, 16])), dim=1))
        logits = torch.cat([head(shared) for head in self.heads.values()], dim=1)
        return cells, logits


def masked_bce(logits, labels):
    # Missing observations have no loss. They are never treated as absence.
    valid = torch.isfinite(labels)
    if not valid.any():
        return logits.sum() * 0
    return F.binary_cross_entropy_with_logits(logits[valid], labels[valid])


def fit(data, seed=42, epochs=20):
    torch.manual_seed(seed)
    x = data["x"]
    model = Evidence(x.size(-1), data["tasks"])
    model.mean.copy_(x.mean(0, keepdim=True))
    model.std.copy_(x.std(0, keepdim=True, correction=0).clamp_min(1e-5))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.02)
    for _ in range(epochs):
        for idx in torch.randperm(len(x)).split(64):
            cells, attrs = model(x[idx])
            loss = masked_bce(attrs, data["y"][idx]) + masked_bce(cells, data["cells"][idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model.eval()


def metrics(pred, target):
    pred, target = pred.bool(), target.bool()
    rates = [(pred[target == k] == k).float().mean().item() for k in (False, True)
             if (target == k).any()]
    return dict(n=len(pred), positives=int(target.sum()), correct=int((target == pred).sum()),
                balanced_accuracy=round(sum(rates) / 2, 4) if len(rates) == 2 else None)


def load(root, split):
    data = torch.load(root / f"{split}.pt", map_location="cpu", weights_only=True)
    if data["vit"] != REVISION or data["tasks"] != TASKS:
        raise ValueError("incompatible feature cache")
    return data


def restore(root):
    state = torch.load(root / "heads.pt", weights_only=True, map_location="cpu")
    model = Evidence(state["mean"].size(-1), TASKS)
    model.load_state_dict(state)
    return model.eval()


def main(root):
    train, test = load(root, "Training"), load(root, "Test")
    if set(train["ids"]) & set(test["ids"]):
        raise ValueError("overlapping image IDs")
    model = fit(train)
    torch.save(model.state_dict(), root / "heads.pt")
    with torch.no_grad():
        cells, attrs = model(test["x"])
    stats = {"grid_mae": round((cells.sigmoid() - test["cells"]).abs().mean().item(), 4)}
    for j, name in enumerate(TASKS):
        stats[name] = metrics(attrs[:, j] >= 0, test["y"][:, j])
    return stats


if __name__ == "__main__":
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    print(json.dumps(main(args.root), indent=2))
