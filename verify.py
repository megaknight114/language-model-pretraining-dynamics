"""Recompute the headline quantities from archived evidence. Run with Python 3.10+."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("Run without -O to enable the checks.")

def rows(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))

for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
    checksum, filename = line.split("  ", 1)
    assert hashlib.sha256((ROOT / filename).read_bytes()).hexdigest() == checksum, filename

from statistics import mean

data = rows("forecast/predictions.csv")
assert len(data) == 128 and len({r["corpus"] for r in data}) == 8
scores = [float(r["best"]) for r in data]
total = sum((x - mean(scores))**2 for x in scores)
for row in rows("forecast/results.csv"):
    if row["split"] != "all":
        continue
    key = row["model"]
    errors = [float(r[key]) - x for r, x in zip(data, scores)]
    mae = mean(map(abs, errors))
    r2 = 1 - sum(d*d for d in errors)/total
    assert abs(mae - float(row["mae"])) < 1e-6
    assert abs(r2 - float(row["r2"])) < 1e-6
    print(f"{key}: MAE {mae:.5f}, R2 {r2:.5f}")
g = {r["mode"]: r for r in rows("gradient/summary.csv")}
diff = float(g["keep"]["test"]) - float(g["full"]["test"])
assert abs(diff - float(g["keep"]["test_delta"])) < 1e-8
print(f"Auxiliary method minus baseline: {diff:+.5f} nats per token")
