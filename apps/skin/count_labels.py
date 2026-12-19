"""Aggregate the official public SCIN scin_labels.csv, without reading photos."""
import ast
import csv
import hashlib
import sys
from pathlib import Path


def count(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        cases = {}
        for row in csv.DictReader(f):
            key = row["case_id"]
            if not key or key in cases:
                raise ValueError("Expected one label row per case")
            cases[key] = ast.literal_eval(row["weighted_skin_condition_label"] or "{}") or {}
    print("sha256", hashlib.sha256(path.read_bytes()).hexdigest())
    print("cases", len(cases))
    for label in ("Scar Condition", "Acne", "Skin striae"):
        hits = [row for row in cases.values() if label in row]
        print(label, "listed", len(hits), "only label", sum(len(row) == 1 for row in hits))


if __name__ == "__main__":
    count(Path(sys.argv[1]))
