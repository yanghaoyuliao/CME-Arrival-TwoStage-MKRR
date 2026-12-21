"""Run with Python 3 and NumPy. Read original per-event predictions, leave sources unchanged."""
import csv
from pathlib import Path
from random import Random

import numpy as np

root = Path(__file__).resolve().parents[1]
base = root / "Figures4-7_ESWA"
with (base / "alternatives/data/events.csv").open(encoding="utf-8-sig") as fp:
    rows = list(csv.DictReader(fp))
with (base / "checks/contrasts.csv").open(encoding="utf-8-sig") as fp:
    reference = list(csv.DictReader(fp))


def column(name):
    return np.array([float(row[name] or "nan") for row in rows])


def rounded(values):
    return tuple(f"{v:.2f}" for v in values)


n = len(rows)
assert n == len(set(row["event_id"] for row in rows)) == 298
observed = column("true_hours")
residual = column("pred_hours") - observed
absolute = abs(residual)
folds = column("fold")
fold_mae = np.array([absolute[folds == k].mean() for k in range(10)])
print("Fold mean, SD, pooled MAE (h)", rounded([fold_mae.mean(), fold_mae.std(), absolute.mean()]))
assert rounded([fold_mae.mean(), fold_mae.std(), absolute.mean()]) == ("11.89", "1.02", "11.88")
mass = column("log10M_true")
print("Overestimates at log mass >= 15", sum((mass >= 15) & (column("log_mass_hat") > mass)), "of", sum(mass >= 15))
estimated_fast = column("v_hat") >= 1000
catalog_fast = column("v_true") >= 1000
print("Estimated fast, catalog fast, overlap", estimated_fast.sum(), catalog_fast.sum(), sum(estimated_fast & catalog_fast))
assert rounded([absolute[estimated_fast].mean(), absolute[catalog_fast].mean()]) == ("8.83", "10.12")
q1, median, q3, p90 = np.percentile(absolute, [25, 50, 75, 90])
print("Q1, median, Q3, IQR, P90 (h)", rounded([q1, median, q3, q3 - q1, p90]))
assert rounded([q3 - q1, p90]) == ("12.41", "24.77")
counts = [int(sum(absolute <= window)) for window in [6, 12, 18, 24]]
tails = [int(sum(residual < -24)), int(sum(residual > 24)), int(sum((residual < -24) & (observed >= 75)))]
print("Within 6/12/18/24 h", counts, "Early >24 h, late >24 h, early >24 h with T>=75 h", tails)
assert counts == [106, 182, 232, 266] and tails == [20, 12, 19]
print("Pooled difference and paired 95% interval (h)")
rng = Random(394)
indices = np.fromiter((rng.randrange(n) for _ in range(10_000 * n)), dtype=np.int32).reshape(10_000, n)
names = ["T_imagenet_h", "T_motion_c23_h", "T_motion_disk_h", "T_paired_c23_h",
         "T_s2_trans_group_h", "T_s2_trans_frame_h", "T_catalog_aux_h"]
assert len(reference) == len(names)
for name, ref in zip(names, reference):
    difference = abs(column(name) - observed) - absolute
    bounds = np.percentile(difference[indices].mean(axis=1), [2.5, 97.5])
    result = rounded([difference.mean(), *bounds])
    print(ref["model"], result)
    # Some comparator predictions in events.csv are rounded to four decimals.
    assert result == rounded(float(ref[field]) for field in ["delta", "lower", "upper"])
