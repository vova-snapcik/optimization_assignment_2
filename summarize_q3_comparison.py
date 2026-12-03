"""Build the side-by-side Q3 metrics required for the report."""

import csv
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent / "results" / "Q3"
CASES = [
    ("Deterministic expected-parameter baseline", "N1", "deterministic_expected_BB_softIR_summary.csv", "deterministic_expected_BB_softIR_metrics.csv", "out_of_sample_100_deterministic_expected_BB_softIR.csv", 0.0, 1000.0),
    ("Expected BB + soft IR", "N3", "in_sample_N3_expectedBBIR_soft_summary.csv", "in_sample_N3_expectedBBIR_soft_scenario_metrics.csv", "out_of_sample_100_results_N3_expectedBBIR_soft.csv", 0.0, 1000.0),
    ("Expected BB + soft IR", "N5", "in_sample_N5_expectedBBIR_soft_summary.csv", "in_sample_N5_expectedBBIR_soft_scenario_metrics.csv", "out_of_sample_100_results_N5_expectedBBIR_soft.csv", 0.0, 1000.0),
    ("Expected BB + soft IR", "N10", "in_sample_N10_expectedBBIR_soft_summary.csv", "in_sample_N10_expectedBBIR_soft_scenario_metrics.csv", "out_of_sample_100_results_N10_expectedBBIR_soft.csv", 0.0, 1000.0),
    ("CVaR + expected BB + soft IR", "N5 lambda=0.5", "in_sample_N5_CVaR_w0p5_expectedBB_softIR_summary.csv", "in_sample_N5_CVaR_w0p5_expectedBB_softIR_metrics.csv", "out_of_sample_100_N5_CVaR_w0p5_expectedBB_softIR.csv", 0.5, 1000.0),
    ("Chance + expected BB + soft IR", "N5 epsilon=0", "in_sample_N5_CC_eps0_expectedBB_softIR_summary.csv", "in_sample_N5_CC_eps0_expectedBB_softIR_metrics.csv", "out_of_sample_100_N5_CC_eps0_expectedBB_softIR.csv", 0.0, 1000.0),
    ("Chance + expected BB + soft IR", "N5 epsilon=0.2", "in_sample_N5_CC_eps0p2_expectedBB_softIR_summary.csv", "in_sample_N5_CC_eps0p2_expectedBB_softIR_metrics.csv", "out_of_sample_100_N5_CC_eps0p2_expectedBB_softIR.csv", 0.2, 1000.0),
]


def rows(filename):
    with (ROOT / filename).open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def array(data, key):
    return np.asarray([float(row[key]) for row in data], dtype=float)


summary_rows = []
for family, case, model_file, in_file, out_file, risk_parameter, rho in CASES:
    model = rows(model_file)[0]
    in_data = rows(in_file)
    out_data = rows(out_file)
    ir_data = rows(f"{Path(out_file).stem}_ir_summary.csv")[0]

    in_cost = array(in_data, "community_cost_DKK_per_day")
    in_connection = array(in_data, "connection_cost_DKK_per_day")
    in_private = array(in_data, "private_cost_DKK_per_day")
    in_excess = array(in_data, "cap_exceedance_kWh")
    in_cap_paths = int(np.sum(in_excess > 1e-6))
    expected_cost = float(model["expected_cost_DKK_per_day"])
    in_ir_slack = float(model["total_expected_ir_slack_DKK_per_day"])
    in_cvar = float(model["cvar_cost_DKK_per_day"]) if model.get("cvar_cost_DKK_per_day") else None
    targeted_in_objective = (
        (1.0 - risk_parameter) * expected_cost + risk_parameter * in_cvar + rho * in_ir_slack
        if family.startswith("CVaR") and in_cvar is not None
        else expected_cost + rho * in_ir_slack
    )

    costs = array(out_data, "total_cost_DKK")
    connection = array(out_data, "connection_cost_DKK")
    private = array(out_data, "private_cost_DKK")
    exceed = array(out_data, "exceedance_kWh")
    balances = array(out_data, "budget_balance_DKK")
    ir_slack_oos = float(ir_data["total_expected_ir_slack_DKK_per_day"])
    cvar90 = float(np.sort(costs)[-max(1, int(np.ceil(0.10 * len(costs)))):].mean())
    targeted_oos = (
        (1.0 - risk_parameter) * float(costs.mean()) + risk_parameter * cvar90 + rho * ir_slack_oos
        if family.startswith("CVaR")
        else float(costs.mean()) + rho * ir_slack_oos
    )

    summary_rows.append({
        "model_family": family,
        "case": case,
        "status": model["status"],
        "mip_gap": float(model["mip_gap"]),
        "solve_time_seconds": float(model["solve_time_seconds"]),
        "in_sample_targeted_objective": targeted_in_objective,
        "in_sample_mean_cost": float(in_cost.mean()),
        "in_sample_p90_cost": float(np.quantile(in_cost, 0.90)),
        "in_sample_mean_connection_cost": float(in_connection.mean()),
        "in_sample_p90_connection_cost": float(np.quantile(in_connection, 0.90)),
        "in_sample_mean_private_cost": float(in_private.mean()),
        "in_sample_p90_private_cost": float(np.quantile(in_private, 0.90)),
        "in_sample_cap_violating_paths": in_cap_paths,
        "in_sample_mean_cap_exceedance_kWh": float(in_excess.mean()),
        "in_sample_expected_IR_slack": in_ir_slack,
        "out_of_sample_targeted_objective": targeted_oos,
        "out_of_sample_mean_cost": float(costs.mean()),
        "out_of_sample_p90_cost": float(np.quantile(costs, 0.90)),
        "out_of_sample_CVaR90_cost": cvar90,
        "out_of_sample_mean_connection_cost": float(connection.mean()),
        "out_of_sample_p90_connection_cost": float(np.quantile(connection, 0.90)),
        "out_of_sample_mean_private_cost": float(private.mean()),
        "out_of_sample_p90_private_cost": float(np.quantile(private, 0.90)),
        "out_of_sample_cap_violating_paths": int(np.sum(exceed > 1e-6)),
        "out_of_sample_mean_cap_exceedance_kWh": float(exceed.mean()),
        "out_of_sample_budget_deficit_paths": int(np.sum(balances < -1e-6)),
        "out_of_sample_members_violating_expected_IR": int(ir_data["members_violating_expected_ir"]),
        "out_of_sample_expected_IR_slack": ir_slack_oos,
    })

target = ROOT / "q3_expected_constraint_comparison.csv"
with target.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=summary_rows[0].keys())
    writer.writeheader()
    writer.writerows(summary_rows)
print("Wrote:", target)
