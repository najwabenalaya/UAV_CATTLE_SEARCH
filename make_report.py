#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MILP performance report (UCS-ST, no adjacency) — x-axis = total nodes J = G^2
Outputs:
  - milp_runs_flat.csv
  - milp_degradation_summary_by_J.csv
  - milp_walls.txt
  - plot_pct_opt_vs_J.png / .pdf
  - plot_med_gap_vs_J.png / .pdf
  - plot_med_nodes_vs_J.png / .pdf
"""

import os, json, csv, math
from collections import defaultdict
from typing import Any, Dict, List, Optional

import numpy as np
import matplotlib.pyplot as plt

# ------------------------- Config -------------------------

# Keep only runs with no-adjacency (matches your setup)
FILTER_NO_ADJACENCY_ONLY = True

# Optional prior filter (e.g., "random", "uniform", "sparse"); None = include all
PRIOR_FILTER: Optional[str] = None

# Filenames
OUT_FLAT_CSV   = "milp_runs_flat.csv"
OUT_SUMMARY_CSV= "milp_degradation_summary_by_J.csv"
OUT_WALLS_TXT  = "milp_walls.txt"

# Separate figures
PNG_PCT  = "plot_pct_opt_vs_J.png"
PDF_PCT  = "plot_pct_opt_vs_J.pdf"
PNG_GAP  = "plot_med_gap_vs_J.png"
PDF_GAP  = "plot_med_gap_vs_J.pdf"
PNG_NODE = "plot_med_nodes_vs_J.png"
PDF_NODE = "plot_med_nodes_vs_J.pdf"

# --------------------- Helpers ----------------------------

STATUS_MAP = {
    "2": "OPTIMAL",
    "9": "TIME_LIMIT",
    "3": "INFEASIBLE",
    "4": "INF_OR_UNBD",
    "5": "UNBOUNDED",
    "6": "CUTOFF",
    "7": "ITERATION_LIMIT",
    "8": "NODE_LIMIT",
    "10": "SOLUTION_LIMIT",
    "11": "INTERRUPTED",
    "12": "NUMERIC",
    "13": "SUBOPTIMAL",
}

def norm_status(s: Any) -> str:
    s = str(s).upper()
    return STATUS_MAP.get(s, s)

def median(xs: List[Optional[float]]) -> Optional[float]:
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not xs: return None
    xs.sort()
    n = len(xs)
    return xs[n//2] if n % 2 else 0.5 * (xs[n//2-1] + xs[n//2])

def safe_ratio(a: Optional[float], b: Optional[float]) -> Optional[float]:
    if a is None or b is None or b == 0: return None
    try: return a / b
    except Exception: return None

def load_runs(root: str = ".") -> List[Dict[str, Any]]:
    rows = []
    for d in os.listdir(root):
        if not d.startswith("ucsst-"): continue
        p = os.path.join(d, "run-metrics.json")
        if not os.path.isfile(p): continue
        try:
            with open(p, "r") as f:
                r = json.load(f)
        except Exception:
            continue

        r["dir"] = d
        r["status"] = norm_status(r.get("status", ""))
        r["prior"]  = r.get("prior") or "random"

        adj = r.get("adjacent", False)
        r["adjacent"] = bool(adj in (True, "true", "True", 1, "1"))

        G = r.get("G")
        if G is None:
            grid = str(r.get("grid", ""))
            if "x" in grid:
                try: G = int(grid.split("x")[0])
                except Exception: G = None
        r["G"] = G
        r["J"] = (G * G) if G is not None else None

        r["bound_ratio"] = safe_ratio(r.get("obj_bound"), r.get("obj_val"))
        rows.append(r)
    return rows

def save_two(fig: plt.Figure, png_path: str, pdf_path: str, dpi: int = 180):
    fig.tight_layout()
    fig.savefig(png_path, dpi=dpi)
    fig.savefig(pdf_path)

# --------------------------- Main -------------------------

def main():
    rows = load_runs(".")
    if not rows:
        raise SystemExit("No run-metrics.json found under ucsst-*/")

    if FILTER_NO_ADJACENCY_ONLY:
        rows = [r for r in rows if not r["adjacent"]]
    if PRIOR_FILTER is not None:
        rows = [r for r in rows if r["prior"] == PRIOR_FILTER]

    rows = [r for r in rows if r.get("G") is not None and r.get("J") is not None]
    if not rows:
        raise SystemExit("No valid rows after filtering (check G/J/prior/adjacency).")

    # Flat CSV of raw runs (for archival)
    all_keys = sorted({k for r in rows for k in r.keys()})
    with open(OUT_FLAT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=all_keys)
        w.writeheader()
        w.writerows(rows)

    # Group by total nodes J
    byJ = defaultdict(list)
    for r in rows: byJ[r["J"]].append(r)

    summary = []
    for J in sorted(byJ):
        arr = byJ[J]
        n = len(arr)
        n_opt = sum(1 for a in arr if a["status"] == "OPTIMAL")
        pct_opt = 100.0 * n_opt / n if n else 0.0

        gaps = []
        for a in arr:
            g = a.get("mip_gap")
            if g is None: continue
            try: g = float(g)
            except Exception: continue
            gaps.append(max(0.0, g))

        med_gap = median(gaps)
        med_rt_solved = median([a.get("runtime") for a in arr if a.get("status") == "OPTIMAL"])
        med_nodes = median([a.get("nodes") for a in arr if a.get("nodes") is not None])
        med_br = median([a.get("bound_ratio") for a in arr if a.get("bound_ratio") is not None])

        G_est = int(round(math.sqrt(J))) if J is not None else None
        summary.append({
            "J": J, "G": G_est, "n": n,
            "%OPTIMAL": round(pct_opt, 1),
            "med_gap": None if med_gap is None else round(med_gap, 3),
            "med_runtime_solved": med_rt_solved,
            "med_nodes": med_nodes,
            "med_bound_ratio": None if med_br is None else round(med_br, 3),
        })

    summary = sorted(summary, key=lambda s: s["J"])

    # Summary CSV
    with open(OUT_SUMMARY_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader(); w.writerows(summary)
    print(f"Wrote {OUT_SUMMARY_CSV}")

    # Walls
    strict_wall_G = max([s["G"] for s in summary if s["%OPTIMAL"] == 100.0], default=None)
    practical_wall_G = max([s["G"] for s in summary if s["%OPTIMAL"] >= 95.0], default=None)
    strict_wall_J = strict_wall_G**2 if strict_wall_G is not None else None
    practical_wall_J = practical_wall_G**2 if practical_wall_G is not None else None

    with open(OUT_WALLS_TXT, "w") as f:
        f.write("Walls computed with x-axis = total nodes J = G^2 (no adjacency)\n")
        f.write(f"Strict wall (100% OPTIMAL):  G={strict_wall_G}, J={strict_wall_J}\n")
        f.write(f"Practical wall (≥95% OPTIMAL): G={practical_wall_G}, J={practical_wall_J}\n")
    print(f"Wrote {OUT_WALLS_TXT}")

    # ------------- Separate Figures (PNG + PDF each) -------------

    Js   = [s["J"] for s in summary]
    xtks = sorted(set(Js))

    # 1) % OPTIMAL vs J
    fig1 = plt.figure(figsize=(5, 3.6))
    ax1 = fig1.add_subplot(111)
    ax1.plot(Js, [s["%OPTIMAL"] for s in summary], marker="o")
    ax1.set_title("% OPTIMAL vs total nodes")
    ax1.set_xlabel("Total nodes J = G²")
    ax1.set_ylabel("%")
    ax1.set_xticks(xtks)
    ax1.grid(alpha=0.3)
    save_two(fig1, PNG_PCT, PDF_PCT)
    plt.close(fig1)
    print(f"Saved {PNG_PCT} and {PDF_PCT}")

    # 2) Median MIP gap vs J
    fig2 = plt.figure(figsize=(5, 3.6))
    ax2 = fig2.add_subplot(111)
    ax2.plot(Js, [np.nan if s['med_gap'] is None else s['med_gap'] for s in summary], marker="o")
    ax2.set_title("Median MIP gap vs total nodes")
    ax2.set_xlabel("Total nodes J = G²")
    ax2.set_ylabel("gap")
    ax2.set_xticks(xtks)
    ax2.grid(alpha=0.3)
    save_two(fig2, PNG_GAP, PDF_GAP)
    plt.close(fig2)
    print(f"Saved {PNG_GAP} and {PDF_GAP}")

    # 3) Median nodes explored vs J (log y)
    fig3 = plt.figure(figsize=(5, 3.6))
    ax3 = fig3.add_subplot(111)
    ax3.plot(Js, [np.nan if s['med_nodes'] is None else s['med_nodes'] for s in summary], marker="o")
    ax3.set_yscale("log")
    ax3.set_title("Median nodes explored vs total nodes (log)")
    ax3.set_xlabel("Total nodes J = G²")
    ax3.set_ylabel("nodes")
    ax3.set_xticks(xtks)
    ax3.grid(alpha=0.3)
    save_two(fig3, PNG_NODE, PDF_NODE)
    plt.close(fig3)
    print(f"Saved {PNG_NODE} and {PDF_NODE}")

    # Console table
    print("\nJ  G  n  %OPT  med_gap  med_rt(solved)  med_nodes  med_bound_ratio")
    for s in summary:
        print(f'{s["J"]:2d} {s["G"]:2d} {s["n"]:2d} {s["%OPTIMAL"]:5.1f} '
              f'{str(s["med_gap"]).rjust(7)} {str(s["med_runtime_solved"]).rjust(14)} '
              f'{str(s["med_nodes"]).rjust(10)} {str(s["med_bound_ratio"]).rjust(16)}')


if __name__ == "__main__":
    main()
