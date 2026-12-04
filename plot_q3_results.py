"""Summarize and plot the common 100-path Q3 out-of-sample comparisons."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_DIR / "results" / "Q3"

experiments = [
    ("Deterministic expected baseline", "out_of_sample_100_deterministic_expected_BB_softIR.csv", "Deterministic baseline", "SUBOPT(9)"),
    ("Expected BB+IR N=3", "out_of_sample_100_results_N3_expectedBBIR_soft.csv", "Expected BB+IR", "SUBOPT(9)"),
    ("Expected BB+IR N=5", "out_of_sample_100_results_N5_expectedBBIR_soft.csv", "Expected BB+IR", "SUBOPT(9)"),
    ("Expected BB+IR N=10", "out_of_sample_100_results_N10_expectedBBIR_soft.csv", "Expected BB+IR", "SUBOPT(9)"),
    ("CVaR λ=0.5 + expected BB/IR", "out_of_sample_100_N5_CVaR_w0p5_expectedBB_softIR.csv", "CVaR + expected BB/IR", "SUBOPT(9)"),
    ("Chance ε=0 + expected BB/IR", "out_of_sample_100_N5_CC_eps0_expectedBB_softIR.csv", "Chance + expected BB/IR", "SUBOPT(9)"),
    ("Chance ε=0.2 + expected BB/IR", "out_of_sample_100_N5_CC_eps0p2_expectedBB_softIR.csv", "Chance + expected BB/IR", "SUBOPT(9)"),
]

summaries = []
for label, filename, family, status in experiments:
    with (RESULTS_DIR / filename).open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    costs = np.asarray([float(row["total_cost_DKK"]) for row in rows])
    connection = np.asarray([float(row["connection_cost_DKK"]) for row in rows])
    private = np.asarray([float(row["private_cost_DKK"]) for row in rows])
    exceedance = np.asarray([float(row["exceedance_kWh"]) for row in rows])
    balances = np.asarray([float(row["budget_balance_DKK"]) for row in rows])
    ir_path = RESULTS_DIR / f"{Path(filename).stem}_ir_summary.csv"
    ir_summary = {}
    if ir_path.exists():
        with ir_path.open(newline="", encoding="utf-8") as file:
            ir_summary = next(csv.DictReader(file))
    sorted_costs = np.sort(costs)
    summaries.append(
        {
            "model": label,
            "family": family,
            "status": status,
            "n_oos": len(rows),
            "mean_cost_DKK_per_day": float(costs.mean()),
            "mean_connection_cost_DKK_per_day": float(connection.mean()),
            "mean_private_cost_DKK_per_day": float(private.mean()),
            "p90_connection_cost_DKK_per_day": float(np.quantile(connection, 0.90)),
            "p90_private_cost_DKK_per_day": float(np.quantile(private, 0.90)),
            "worst_cost_DKK_per_day": float(costs.max()),
            "median_cost_DKK_per_day": float(np.median(costs)),
            "p90_cost_DKK_per_day": float(np.quantile(costs, 0.90)),
            "cvar90_cost_DKK_per_day": float(sorted_costs[90:].mean()),
            "cap_violation_paths": int((exceedance > 1e-6).sum()),
            "mean_cap_exceedance_kWh": float(exceedance.mean()),
            "budget_deficit_paths": int((balances < -1e-6).sum()),
            "members_violating_expected_ir": int(ir_summary["members_violating_expected_ir"])
            if ir_summary else "not evaluated",
            "total_expected_ir_slack_DKK_per_day": float(ir_summary["total_expected_ir_slack_DKK_per_day"])
            if ir_summary else "not evaluated",
        }
    )

summary_path = RESULTS_DIR / "q3_oos_comparison_summary.csv"
with summary_path.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=summaries[0].keys())
    writer.writeheader()
    writer.writerows(summaries)

colors = {
    "Deterministic baseline": "#555555",
    "Risk-neutral": "#3568a8",
    "Expected BB+IR": "#835c8c",
    "CVaR": "#d17a22",
    "CVaR + expected BB/IR": "#ad6f31",
    "Budget balance": "#7b5ba7",
    "Chance constraint": "#31856b",
    "Chance + expected BB/IR": "#2c6e60",
}
markers = {"OPTIMAL": "o", "SUBOPT(9)": "X"}
point_labels = {
    "Deterministic expected baseline": "Baseline",
    "Expected BB+IR N=3": "N=3",
    "Expected BB+IR N=5": "N=5",
    "Expected BB+IR N=10": "N=10",
    "CVaR λ=0.5 + expected BB/IR": "CVaR 0.5",
    "Chance ε=0 + expected BB/IR": "Chance 0",
    "Chance ε=0.2 + expected BB/IR": "Chance 0.2",
}
label_offsets = {
    "Deterministic expected baseline": (12, -16),
    "Expected BB+IR N=3": (12, 12),
    "Expected BB+IR N=5": (12, -18),
    "Expected BB+IR N=10": (14, 32),
    "CVaR λ=0.5 + expected BB/IR": (14, -22),
    "Chance ε=0 + expected BB/IR": (12, 10),
    "Chance ε=0.2 + expected BB/IR": (12, -14),
}

fig, (ax_tradeoff, ax_tail) = plt.subplots(
    1, 2, figsize=(13, 6.5), gridspec_kw={"width_ratios": [1.2, 1]}
)
for row in summaries:
    ax_tradeoff.scatter(
        row["mean_cap_exceedance_kWh"],
        row["mean_cost_DKK_per_day"],
        color=colors[row["family"]],
        marker=markers[row["status"]],
        s=90,
        edgecolor="black",
        linewidth=0.5,
    )
    label = point_labels[row["model"]]
    offset = label_offsets[row["model"]]
    ax_tradeoff.annotate(
        label,
        (row["mean_cap_exceedance_kWh"], row["mean_cost_DKK_per_day"]),
        xytext=offset,
        textcoords="offset points",
        ha="left",
        va="top" if offset[1] < 0 else "bottom",
        fontsize=7.5,
        bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "#dddddd", "lw": 0.35, "alpha": 1.0},
        zorder=5,
    )
ax_tradeoff.set_xlim(18, 56)
ax_tradeoff.set_ylim(560, 890)
ax_tradeoff.set_xlabel("Mean out-of-sample cap exceedance (kWh/day)")
ax_tradeoff.set_ylabel("Mean out-of-sample community cost (DKK/day)")
ax_tradeoff.set_title("Cost and cap-exceedance trade-off")
ax_tradeoff.grid(True, alpha=0.25)

bar_rows = sorted(summaries, key=lambda row: row["cvar90_cost_DKK_per_day"])
y = np.arange(len(bar_rows))
ax_tail.barh(
    y,
    [row["cvar90_cost_DKK_per_day"] for row in bar_rows],
    color=[colors[row["family"]] for row in bar_rows],
    alpha=0.9,
)
ax_tail.set_yticks(y, [row["model"] for row in bar_rows])
ax_tail.set_xlabel("Out-of-sample CVaR 90% (DKK/day)")
ax_tail.set_title("Tail cost across the same test paths")
ax_tail.grid(axis="x", alpha=0.25)

fig.suptitle("Question 3: out-of-sample cost and risk (100 scenarios)", y=0.98)
fig.tight_layout(rect=(0, 0.02, 1, 0.93))
figure_path = RESULTS_DIR / "fig_q3_oos_cost_risk.png"
fig.savefig(figure_path, dpi=180, bbox_inches="tight")
print("Wrote:", summary_path)
print("Wrote:", figure_path)
