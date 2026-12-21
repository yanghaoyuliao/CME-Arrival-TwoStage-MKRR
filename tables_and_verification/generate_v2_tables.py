#!/usr/bin/env python3
"""Generate Tables 1-4 in 初稿/figures (100% pure Main Model S1-Phys + S2-Arr conclusions)."""

import csv
import json
import math
from pathlib import Path

OUT_FIG = Path("/Users/liaoyanghaoyu/Documents/ChatGPT/spaceWeather/初稿/figures")
master = json.loads((OUT_FIG / "results_summary_metrics_v2.json").read_text(encoding="utf-8"))
oof_rows = list(csv.DictReader((OUT_FIG / "results_plot_data_oof298_v2.csv").open(encoding="utf-8")))


def mean(xs):
    return sum(xs) / len(xs)


def quantile(xs, q):
    s = sorted(xs)
    pos = q * (len(s) - 1)
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    return s[lo] if lo == hi else s[lo] + (pos - lo) * (s[hi] - s[lo])


def parse_f(s):
    return float(s) if s not in ("", "nan", "NaN", "None") else float("nan")


# Remove old comparison table filenames if present
for old_name in ("table2_arrival_time_comparison.csv", "table4_ablation_and_generalization.csv"):
    old_p = OUT_FIG / old_name
    if old_p.exists():
        old_p.unlink()

# -----------------------------------------------------------------------------
# Table 1 (Section 4.1): Stage-1 Physical Parameter Recognition (S1-Phys)
# -----------------------------------------------------------------------------
t1_path = OUT_FIG / "table1_physical_parameter_estimation.csv"
with t1_path.open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow([
        "Parameter", "Unit", "Subset_or_Regime", "N_valid",
        "CV_MAE_mean_SD", "Pooled_MAE", "Pooled_MedAE", "Pooled_RMSE", "Pooled_Bias",
        "CV_r_mean_SD", "Pooled_r", "Spearman_rho", "R2",
        "Tolerance_Criterion", "Tolerance_Hit_Rate"
    ])
    s1_main = master["stage1_stats"]["main_transfer"]
    ranges_main = master["stage1_ranges_main"]
    param_specs = [
        ("v", "Linear speed (v)"),
        ("w", "Apparent angular width (w)"),
        ("a", "Acceleration (a)"),
        ("log10_M", "Log10 mass (log10 M)"),
    ]
    for pkey, plabel in param_specs:
        s = s1_main[pkey]
        fmt = "%.2f" if pkey != "log10_M" else "%.3f"
        sfmt = "%+.2f" if pkey != "log10_M" else "%+.3f"
        w.writerow([
            plabel, s["unit"], "All valid events", s["n"],
            (fmt + " +- " + fmt) % (s["cv_mae"], s["cv_mae_sd"]),
            fmt % s["pooled_mae"],
            fmt % s["pooled_medae"],
            fmt % s["pooled_rmse"],
            sfmt % s["pooled_bias"],
            "%.3f +- %.3f" % (s["cv_r"], s["cv_r_sd"]),
            "%.3f" % s["pooled_r"],
            "%.3f" % s["pooled_rho"],
            "%.3f" % s["pooled_r2"],
            s["tol_desc"],
            "%.2f%% (%d/%d)" % (s["tol_pct"], s["tol_cnt"], s["n"]),
        ])
        for rg in ranges_main[pkey]:
            hit_str = "—"
            if "hit20_pct" in rg:
                hit_str = "%.2f%%" % rg["hit20_pct"]
            elif "hit30_pct" in rg:
                hit_str = "%.2f%%" % rg["hit30_pct"]
            elif "hit2x_pct" in rg:
                hit_str = "%.2f%%" % rg["hit2x_pct"]
            rmse_str = (fmt % rg["rmse"]) if "rmse" in rg else "—"
            w.writerow([
                plabel, s["unit"], rg["group"], rg["n"],
                "—", fmt % rg["mae"], "—", rmse_str, sfmt % rg["bias"],
                "—", "—", "—", "—",
                s["tol_desc"] if hit_str != "—" else "—", hit_str,
            ])

# -----------------------------------------------------------------------------
# Table 2 (Section 4.2): Main Model Arrival-Time Performance Across 10 Folds & Overall
# -----------------------------------------------------------------------------
t2_path = OUT_FIG / "table2_main_arrival_fold_performance.csv"
with t2_path.open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow([
        "Evaluation_Slice", "n_Events", "MAE_h", "MedAE_h", "RMSE_h", "Bias_h",
        "Pearson_r", "Spearman_rho", "R2", "Hit_6h_pct", "Hit_12h_pct", "Hit_24h_pct"
    ])
    m = master["arrival_models"]["main_transfer"]
    for k in range(10):
        sub = [r for r in oof_rows if int(r["fold"]) == k]
        yt = [float(r["T_true_h"]) for r in sub]
        yp = [float(r["T_main_h"]) for r in sub]
        err = [p - y for y, p in zip(yt, yp)]
        ae = [abs(e) for e in err]
        mx, my = mean(yt), mean(yp)
        den = math.sqrt(sum((a - mx) ** 2 for a in yt) * sum((b - my) ** 2 for b in yp))
        rk = sum((a - mx) * (b - my) for a, b in zip(yt, yp)) / den if den > 0 else 0.0
        w.writerow([
            f"Outer Fold {k}", len(sub),
            "%.2f" % mean(ae), "%.2f" % quantile(ae, 0.5),
            "%.2f" % math.sqrt(mean([e * e for e in err])), "%+.2f" % mean(err),
            "%.3f" % rk, "—", "—",
            "%.1f%%" % (sum(1 for x in ae if x <= 6.0) / len(ae) * 100.0),
            "%.1f%%" % (sum(1 for x in ae if x <= 12.0) / len(ae) * 100.0),
            "%.1f%%" % (sum(1 for x in ae if x <= 24.0) / len(ae) * 100.0),
        ])
    w.writerow([
        "10-Fold Mean +- SD", 298,
        "%.2f +- %.2f" % (m["cv_mae"], m["cv_mae_sd"]), "—",
        "%.2f +- %.2f" % (m["cv_rmse"], m["cv_rmse_sd"]),
        "%+.2f +- %.2f" % (m["cv_bias"], m["cv_bias_sd"]),
        "%.3f +- %.3f" % (m["cv_r"], m["cv_r_sd"]), "—", "—",
        "—", "—", "—",
    ])
    w.writerow([
        "Pooled Out-of-Fold (All Events)", 298,
        "%.2f" % m["pooled_mae"], "%.2f" % m["pooled_medae"],
        "%.2f" % m["pooled_rmse"], "%+.2f" % m["pooled_bias"],
        "%.3f" % m["pooled_r"], "%.3f" % m["pooled_rho"], "%.3f" % m["pooled_r2"],
        "%.2f%% (%d/298)" % (m["hit_6h_pct"], m["hit_6h_cnt"]),
        "%.2f%% (%d/298)" % (m["hit_12h_pct"], m["hit_12h_cnt"]),
        "%.2f%% (%d/298)" % (m["hit_24h_pct"], m["hit_24h_cnt"]),
    ])

# -----------------------------------------------------------------------------
# Table 3 (Section 4.3): Main Model Stratified Subgroup Arrival-Time Performance
# -----------------------------------------------------------------------------
t3_path = OUT_FIG / "table3_subgroup_performance.csv"
with t3_path.open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow([
        "Dimension", "Subgroup", "n",
        "MAE_h", "MedAE_h", "RMSE_h", "Bias_h",
        "Hit_6h_pct", "Hit_12h_pct", "Hit_24h_pct"
    ])
    for sg in master["subgroups"]:
        if sg["dimension"] in ("Catalog Speed", "Angular Width", "Remaining Transit Time", "Ambient Solar Wind"):
            w.writerow([
                sg["dimension"], sg["group"], sg["n"],
                "%.2f" % sg["main_mae"],
                "%.2f" % sg["main_medae"],
                "%.2f" % sg["main_rmse"],
                "%+.2f" % sg["main_bias"],
                "%.1f%%" % sg["main_hit6_pct"],
                "%.1f%%" % sg["main_hit12_pct"],
                "%.1f%%" % sg["main_hit24_pct"],
            ])

# -----------------------------------------------------------------------------
# Table 4 (Section 4.4): Main Model Representative Historical CME Case Studies
# -----------------------------------------------------------------------------
t4_path = OUT_FIG / "table4_representative_cases.csv"
by_id = {r["event_id"]: r for r in oof_rows}
selected_cases = [
    ("2003-10-28T11_30_00", "Halloween Extreme Halo Superstorm"),
    ("2012-03-07T00_24_00", "Solar Cycle 24 Ultra-Fast Halo Storm"),
    ("2017-09-04T20_36_00", "September 2017 Fast Halo Event"),
    ("2024-05-10T07_12_00", "May 2024 Gannon Superstorm Halo"),
    ("2015-05-02T09_48_00", "Narrow Flank-Encounter Projection Case"),
    ("2011-10-27T12_00_00", "Slow Halo Interplanetary Deceleration Case"),
]
with t4_path.open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow([
        "Event_ID", "Case_Category", "Onset_UT", "Last_C2_Cutoff_UT", "Observed_Arrival_UT",
        "Catalog_v_kms", "Recognized_v_hat_kms",
        "Catalog_w_deg", "Recognized_w_hat_deg",
        "Catalog_a_ms2", "Recognized_a_hat_ms2",
        "Catalog_log10M_dex", "Recognized_log10M_hat_dex",
        "Observed_T_h", "Predicted_T_hat_h", "Residual_e_h"
    ])
    for eid, cat in selected_cases:
        r = by_id[eid]
        vt, vh = parse_f(r["v_true"]), parse_f(r["v_hat_main"])
        wt, wh = parse_f(r["w_true"]), parse_f(r["w_hat_main"])
        at, ah = parse_f(r["a_true"]), parse_f(r["a_hat_main"])
        mt, mh = parse_f(r["log10M_true"]), parse_f(r["log10M_hat_main"])
        yt, ym = float(r["T_true_h"]), float(r["T_main_h"])
        w.writerow([
            eid, cat, r["onset_ut"], r["last_c2_ut"], r["arrival_ut"],
            "%.0f" % vt, "%.0f" % vh,
            "%.0f" % wt, "%.0f" % wh,
            "%.1f" % at, "%.1f" % ah,
            "%.2f" % mt if not math.isnan(mt) else "NA", "%.2f" % mh,
            "%.2f" % yt, "%.2f" % ym, "%+.2f" % (ym - yt),
        ])

print("Generated 4 pure Main-Model tables:")
for p in sorted(OUT_FIG.glob("table*.csv")):
    print(" ", p.name, p.stat().st_size, "bytes")
