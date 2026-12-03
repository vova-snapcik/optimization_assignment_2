"""Run CVaR or joint-cap variants with expected BB and soft expected IR.

Usage: py q3_constrained_variant_experiment.py cvar 0.5
       py q3_constrained_variant_experiment.py chance 0.2
"""

import copy
import csv
import sys
from pathlib import Path

import numpy as np

from src import scenario_generation as sg
from src.data_loader import _day_profiles, _first_with, _member, load_community
from src.sdp_model import solve_sdp


KIND = sys.argv[1].lower() if len(sys.argv) > 1 else "cvar"
PARAMETER = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
if KIND not in {"cvar", "chance"}:
    raise ValueError("variant must be 'cvar' or 'chance'")
N = 5
SEED = 42
RHO = 1000.0
TIME_LIMIT = 300
TAG = (f"CVaR_w{PARAMETER:g}" if KIND == "cvar" else f"CC_eps{PARAMETER:g}").replace(".", "p")

com = load_community("base", day="d1")
app = com.raw["appliance_params"]
community = com.raw["params"]
rules = sg.load_json("preference_uncertainty_params.json")
week = com.raw["weekly_profiles"]
bus_params = com.raw["bus_params"]
scenarios = sg.draw_preference_scenarios(app, community, rules, n=N, seed=SEED)
bus0 = _first_with(bus_params, "bus_id", community["consumers"][0]["connection_bus"], "bus")
app_day, bus_day = _day_profiles(app, bus0, week, "d1")

scenario_member_sets = []
for scenario in scenarios:
    members = []
    for consumer in community["consumers"]:
        cid = consumer["consumer_id"]
        appliance_data = scenario["members"][cid]
        catalogue = copy.deepcopy(app_day)
        for group, id_key in (("loads", "load_id"), ("DERs", "DER_id"), ("storages", "storage_id")):
            for item in catalogue.get(group, []) or []:
                if item[id_key] in appliance_data:
                    item.update(appliance_data[item[id_key]])
        members.append(_member(consumer, catalogue, bus_day, None, "q3_constrained_variant"))
    scenario_member_sets.append(members)

extra = (
    {"risk_weight": PARAMETER, "cvar_alpha": 0.9}
    if KIND == "cvar"
    else {"chance_epsilon": PARAMETER}
)
result = solve_sdp(
    com,
    scenario_members=scenario_member_sets,
    bb=True,
    ir="best",
    ir_soft=True,
    rho=RHO,
    time_limit=TIME_LIMIT,
    mip_gap=1e-3,
    mip_focus=1,
    verbose=True,
    name=f"SDP_N{N}_{TAG}_expectedBB_softIR",
    **extra,
)

print("Variant:", KIND, PARAMETER)
print("Status:", result["status"])
print("Expected cost:", result["expected_cost"])
print("CVaR cost:", result["cvar_cost"])
print("Expected IR slack:", float(np.sum(result["expected_ir_slack"])))
print("MIP gap:", result["mip_gap"])
print("Solve time (s):", result["solve_time"])

out = Path(__file__).resolve().parent / "results" / "Q3"
out.mkdir(parents=True, exist_ok=True)
with (out / f"in_sample_N{N}_{TAG}_expectedBB_softIR_prices.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["hour", "price_DKK_per_kWh"])
    w.writerows(enumerate(result["x"]))

scenario_exceedance = result["scenario_exceedance"].sum(axis=1)
with (out / f"in_sample_N{N}_{TAG}_expectedBB_softIR_metrics.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["scenario", "community_cost_DKK_per_day", "connection_cost_DKK_per_day", "private_cost_DKK_per_day", "max_import_kW", "cap_exceedance_kWh"])
    for s in range(N):
        w.writerow([s, result["scenario_cost"][s], result["scenario_connection_cost"][s], result["scenario_private_cost"][s].sum(), result["scenario_import"][s].max(), scenario_exceedance[s]])

with (out / f"in_sample_N{N}_{TAG}_expectedBB_softIR_summary.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["n_scenarios", "seed", "variant", "parameter", "status", "expected_cost_DKK_per_day", "cvar_cost_DKK_per_day", "total_expected_ir_slack_DKK_per_day", "in_sample_cap_violating_paths", "mean_in_sample_cap_exceedance_kWh", "mip_gap", "solve_time_seconds"])
    w.writerow([N, SEED, KIND, PARAMETER, result["status"], result["expected_cost"], result["cvar_cost"], np.sum(result["expected_ir_slack"]), int(np.sum(scenario_exceedance > 1e-6)), float(np.mean(scenario_exceedance)), result["mip_gap"], result["solve_time"]])
