"""Deterministic expected-parameter Q3 baseline with expected BB and soft IR."""

import csv
from pathlib import Path

from src.data_loader import load_community
from src.sdp_model import solve_sdp


com = load_community("base", day="d1")
result = solve_sdp(
    com,
    scenario_members=[com.members],
    bb=True,
    ir="best",
    ir_soft=True,
    rho=1000.0,
    time_limit=300,
    mip_gap=1e-3,
    mip_focus=1,
    verbose=True,
    name="Q3_deterministic_expected_parameters_BB_softIR",
)

print("Expected-parameter baseline status:", result["status"])
print("Community cost:", result["expected_cost"])
print("Expected IR slack:", float(result["expected_ir_slack"].sum()))
print("MIP gap:", result["mip_gap"])
print("Solve time (s):", result["solve_time"])

out = Path(__file__).resolve().parent / "results" / "Q3"
out.mkdir(parents=True, exist_ok=True)
with (out / "deterministic_expected_BB_softIR_prices.csv").open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(["hour", "price_DKK_per_kWh"])
    writer.writerows(enumerate(result["x"]))

with (out / "deterministic_expected_BB_softIR_summary.csv").open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(["n_scenarios", "status", "expected_cost_DKK_per_day", "total_expected_ir_slack_DKK_per_day", "mip_gap", "solve_time_seconds"])
    writer.writerow([1, result["status"], result["expected_cost"], result["expected_ir_slack"].sum(), result["mip_gap"], result["solve_time"]])

with (out / "deterministic_expected_BB_softIR_metrics.csv").open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(["scenario", "community_cost_DKK_per_day", "connection_cost_DKK_per_day", "private_cost_DKK_per_day", "max_import_kW", "cap_exceedance_kWh"])
    writer.writerow([0, result["scenario_cost"][0], result["scenario_connection_cost"][0], result["scenario_private_cost"][0].sum(), result["scenario_import"][0].max(), result["scenario_exceedance"][0].sum()])
