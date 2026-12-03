"""Risk-neutral Q3 baseline with expected budget balance and expected IR.

Usage: py q3_expected_constraints_experiment.py [N] [hard|soft]
The scenario samples are nested because seed 42 is reused for every N.
"""

import copy
import csv
import sys
from pathlib import Path

import numpy as np

from src import scenario_generation as sg
from src.data_loader import _day_profiles, _first_with, _member, load_community
from src.sdp_model import solve_sdp


N_IN_SAMPLE = int(sys.argv[1]) if len(sys.argv) > 1 else 5
IR_MODE = sys.argv[2].lower() if len(sys.argv) > 2 else "hard"
MIP_FOCUS = int(sys.argv[3]) if len(sys.argv) > 3 else 1
TIME_LIMIT_SECONDS = int(sys.argv[4]) if len(sys.argv) > 4 else 300
RHO = float(sys.argv[5]) if len(sys.argv) > 5 else 1000.0
if IR_MODE not in {"hard", "soft"}:
    raise ValueError("IR mode must be 'hard' or 'soft'")
IN_SAMPLE_SEED = 42
TAG = f"N{N_IN_SAMPLE}_expectedBBIR_{IR_MODE}"
if MIP_FOCUS != 1:
    TAG += f"_focus{MIP_FOCUS}"
if TIME_LIMIT_SECONDS != 300:
    TAG += f"_tl{TIME_LIMIT_SECONDS}"
if RHO != 1000.0:
    TAG += f"_rho{RHO:g}".replace(".", "p")

com = load_community("base", day="d1")
app = com.raw["appliance_params"]
community = com.raw["params"]
rules = sg.load_json("preference_uncertainty_params.json")
week = com.raw["weekly_profiles"]
bus_params = com.raw["bus_params"]
scenarios = sg.draw_preference_scenarios(
    app, community, rules, n=N_IN_SAMPLE, seed=IN_SAMPLE_SEED
)
bus0 = _first_with(
    bus_params,
    "bus_id",
    community["consumers"][0]["connection_bus"],
    "bus",
)
app_day, bus_day = _day_profiles(app, bus0, week, "d1")

scenario_member_sets = []
for scenario in scenarios:
    scenario_members = []
    for consumer in community["consumers"]:
        cid = consumer["consumer_id"]
        appliances = scenario["members"][cid]
        catalogue = copy.deepcopy(app_day)
        for group, id_key in (("loads", "load_id"), ("DERs", "DER_id"), ("storages", "storage_id")):
            for item in catalogue.get(group, []) or []:
                if item[id_key] in appliances:
                    item.update(appliances[item[id_key]])
        scenario_members.append(
            _member(consumer, catalogue, bus_day, None, "q3_expected_constraints")
        )
    scenario_member_sets.append(scenario_members)

print(f"N={N_IN_SAMPLE}, seed={IN_SAMPLE_SEED}, IR mode={IR_MODE}")
print("Expected budget balance: enforced")
print("Expected IR: hard" if IR_MODE == "hard" else f"Expected IR: soft, rho={RHO:g}")
result = solve_sdp(
    com,
    scenario_members=scenario_member_sets,
    bb=True,
    ir="best",
    ir_soft=(IR_MODE == "soft"),
    rho=RHO,
    objective="welfare",
    time_limit=TIME_LIMIT_SECONDS,
    mip_gap=1e-3,
    mip_focus=MIP_FOCUS,
    verbose=True,
    name=f"SDP_{TAG}",
)

print("Status:", result["status"])
print("Expected community cost:", result["expected_cost"])
print("Expected IR slack:", float(np.sum(result["expected_ir_slack"])))
print("MIP gap:", result["mip_gap"])
print("Solve time (s):", result["solve_time"])

out = Path(__file__).resolve().parent / "results" / "Q3"
out.mkdir(parents=True, exist_ok=True)
with (out / f"in_sample_{TAG}_prices.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["hour", "price_DKK_per_kWh"])
    w.writerows(enumerate(result["x"]))

with (out / f"in_sample_{TAG}_scenario_metrics.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["scenario", "community_cost_DKK_per_day", "connection_cost_DKK_per_day", "private_cost_DKK_per_day", "max_import_kW", "cap_exceedance_kWh"])
    for s in range(N_IN_SAMPLE):
        w.writerow([
            s,
            result["scenario_cost"][s],
            result["scenario_connection_cost"][s],
            result["scenario_private_cost"][s].sum(),
            result["scenario_import"][s].max(),
            result["scenario_exceedance"][s].sum(),
        ])

with (out / f"in_sample_{TAG}_summary.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["n_scenarios", "seed", "ir_mode", "status", "expected_cost_DKK_per_day", "total_expected_ir_slack_DKK_per_day", "mip_gap", "solve_time_seconds"])
    w.writerow([N_IN_SAMPLE, IN_SAMPLE_SEED, IR_MODE, result["status"], result["expected_cost"], np.sum(result["expected_ir_slack"]), result["mip_gap"], result["solve_time"]])
