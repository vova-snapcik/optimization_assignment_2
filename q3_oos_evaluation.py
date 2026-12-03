import csv
from pathlib import Path
import copy
import sys
import numpy as np
import gurobipy as gp
from gurobipy import GRB
from src.data_loader import (
    _day_profiles,
    _first_with,
    _member,
    load_community,
)
from src import scenario_generation as sg
from src.sdp_model import benchmark_costs

def solve_member_response(d, prices):
    """Solve one member's appliance and asset response to fixed hourly prices."""
    model = gp.Model("member_response")
    model.Params.OutputFlag = 0

    T = range(24)
    ref = np.asarray(d.reference_load, dtype=float)
    prices = np.asarray(prices, dtype=float)

    dp = model.addVars(
        T, lb=0,
        ub={t: float(d.load_upper_kWh[t] - ref[t]) for t in T},
        name="dp",
    )
    dm = model.addVars(
        T, lb=0,
        ub={t: float(ref[t] - d.load_lower_kWh[t]) for t in T},
        name="dm",
    )

    g = None
    if d.has_pv:
        g = model.addVars(
            T, lb=0,
            ub={t: float(d.pv_available[t]) for t in T},
            name="pv_used",
        )

    ch = dis = soc = None
    if d.has_battery:
        ch = model.addVars(T, lb=0, ub=d.battery_max_charge_kW, name="charge")
        dis = model.addVars(T, lb=0, ub=d.battery_max_discharge_kW, name="discharge")
        soc = model.addVars(T, lb=0, ub=d.battery_capacity_kWh, name="soc")

        for t in T:
            previous_soc = d.battery_initial_soc_kWh if t == 0 else soc[t - 1]
            model.addConstr(
                soc[t]
                == previous_soc
                + d.battery_charging_efficiency * ch[t]
                - dis[t] / d.battery_discharging_efficiency
            )
        model.addConstr(soc[23] == d.battery_initial_soc_kWh)

    model.addConstr(
        gp.quicksum(dp[t] - dm[t] for t in T)
        >= d.min_daily_energy_kWh - float(ref.sum())
    )

    q = {
        t: ref[t] + dp[t] - dm[t]
        + (ch[t] - dis[t] if d.has_battery else 0)
        - (g[t] if d.has_pv else 0)
        for t in T
    }

    model.setObjective(
        gp.quicksum(
            prices[t] * q[t]
            + d.linear_disutility * (dp[t] + dm[t])
            + (d.pv_marginal_cost * g[t] if d.has_pv else 0)
            for t in T
        ),
        GRB.MINIMIZE,
    )
    model.optimize()

    if model.SolCount == 0:
        raise RuntimeError(f"No response solution for member {d.consumer_id}")

    net_import = np.array([q[t].getValue() for t in T])
    private_cost = sum(
        d.linear_disutility * (dp[t].X + dm[t].X)
        + (d.pv_marginal_cost * g[t].X if d.has_pv else 0)
        for t in T
    )

    return {
        "net_import": net_import,
        "payment": float(prices @ net_import),
        "private_cost": float(private_cost),
    }

PROJECT_DIR = Path(__file__).resolve().parent
price_filename = sys.argv[1] if len(sys.argv) > 1 else "in_sample_5_prices.csv"
output_filename = (
    sys.argv[2] if len(sys.argv) > 2 else "out_of_sample_100_results_N5.csv"
)
n_evaluation_scenarios = int(sys.argv[3]) if len(sys.argv) > 3 else 100
evaluation_seed = int(sys.argv[4]) if len(sys.argv) > 4 else 2026

# Load the saved 24 hourly prices
price_file = PROJECT_DIR / "results" / "Q3" / price_filename
with price_file.open(newline="", encoding="utf-8") as file:
    rows = list(csv.DictReader(file))

prices = [float(row["price_DKK_per_kWh"]) for row in rows]

# Load the community inputs and generate 100 new scenarios
com = load_community("base", day="d1")
app = com.raw["appliance_params"]
community = com.raw["params"]
rules = sg.load_json("preference_uncertainty_params.json")

out_of_sample = sg.draw_preference_scenarios(
    app,
    community,
    rules,
    n=n_evaluation_scenarios,
    seed=evaluation_seed,
)

week = com.raw["weekly_profiles"]
bus_params = com.raw["bus_params"]

bus0 = _first_with(
    bus_params,
    "bus_id",
    community["consumers"][0]["connection_bus"],
    "bus",
)
app_day, bus_day = _day_profiles(app, bus0, week, "d1")

out_member_sets = []

for scenario in out_of_sample:
    scenario_members = []

    for consumer in community["consumers"]:
        consumer_id = consumer["consumer_id"]
        scenario_appliances = scenario["members"][consumer_id]
        consumer_catalogue = copy.deepcopy(app_day)

        for load in consumer_catalogue["loads"]:
            if load["load_id"] in scenario_appliances:
                load.update(scenario_appliances[load["load_id"]])

        for der in consumer_catalogue.get("DERs", []):
            if der["DER_id"] in scenario_appliances:
                der.update(scenario_appliances[der["DER_id"]])

        for storage in consumer_catalogue.get("storages", []):
            if storage["storage_id"] in scenario_appliances:
                storage.update(scenario_appliances[storage["storage_id"]])

        member_data = _member(
            consumer,
            consumer_catalogue,
            bus_day,
            None,
            "q3_oos_test",
        )
        scenario_members.append(member_data)

    out_member_sets.append(scenario_members)

print("Member sets created:", len(out_member_sets))
print("Members in first five sets:", [len(m) for m in out_member_sets[:5]])
print(
    "C1 preferred load at hour 13 in first test scenario:",
    round(out_member_sets[0][0].reference_load[12], 3),
)

p = np.asarray(com.energy_price, dtype=float)
cap = np.asarray(com.contract.capacity_limit_kW, dtype=float)
discount = 1.0 - com.contract.tariff_discount_ratio
alpha = com.contract.penalty_DKK_per_kWh
ti = com.import_tariff
te = com.export_tariff
ir_benchmark = benchmark_costs(com, "best")

oos_results = []
scenario_member_costs = []

for scenario_id, members in enumerate(out_member_sets):
    responses = [solve_member_response(member, prices) for member in members]

    # Aggregate members' net imports at the community connection point
    community_net = np.sum(
        [response["net_import"] for response in responses],
        axis=0,
    )
    Pimp = np.maximum(community_net, 0.0)
    Pexp = np.maximum(-community_net, 0.0)
    exceedance = np.maximum(Pimp - cap, 0.0)

    connection_cost = float(np.sum(
        p * community_net
        + discount * (ti * Pimp + te * Pexp)
        + alpha * exceedance
    ))
    private_cost = sum(response["private_cost"] for response in responses)
    payments_collected = sum(response["payment"] for response in responses)
    member_costs = np.asarray(
        [response["payment"] + response["private_cost"] for response in responses],
        dtype=float,
    )
    ir_violations = np.maximum(member_costs - ir_benchmark, 0.0)
    scenario_member_costs.append(member_costs)

    oos_results.append({
        "scenario": scenario_id,
        "connection_cost_DKK": connection_cost,
        "private_cost_DKK": private_cost,
        "total_cost_DKK": connection_cost + private_cost,
        "peak_import_kW": float(Pimp.max()),
        "exceedance_kWh": float(exceedance.sum()),
        "payments_collected_DKK": payments_collected,
        "budget_balance_DKK": payments_collected - connection_cost,
        "ir_violating_members": int(np.sum(ir_violations > 1e-6)),
        "ir_violation_total_DKK": float(ir_violations.sum()),
        "max_member_ir_violation_DKK": float(ir_violations.max()),
    })

scenario_member_costs = np.asarray(scenario_member_costs)
mean_member_cost = scenario_member_costs.mean(axis=0)
expected_ir_violation_by_member = np.maximum(mean_member_cost - ir_benchmark, 0.0)
ir_summary = {
    "n_scenarios": len(oos_results),
    "seed": evaluation_seed,
    "members_violating_expected_ir": int(np.sum(expected_ir_violation_by_member > 1e-6)),
    "total_expected_ir_slack_DKK_per_day": float(expected_ir_violation_by_member.sum()),
    "mean_scenario_ir_violating_members": float(
        np.mean([row["ir_violating_members"] for row in oos_results])
    ),
    "paths_with_any_ir_violation": int(
        np.sum([row["ir_violating_members"] > 0 for row in oos_results])
    ),
}

output_dir = PROJECT_DIR / "results" / "Q3"
output_dir.mkdir(parents=True, exist_ok=True)

with (output_dir / output_filename).open(
    "w",
    newline="",
    encoding="utf-8",
) as file:
    writer = csv.DictWriter(file, fieldnames=oos_results[0].keys())
    writer.writeheader()
    writer.writerows(oos_results)

summary_filename = Path(output_filename).with_name(
    f"{Path(output_filename).stem}_ir_summary.csv"
)
with (output_dir / summary_filename).open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=ir_summary.keys())
    writer.writeheader()
    writer.writerow(ir_summary)

costs = [row["total_cost_DKK"] for row in oos_results]
print("Evaluation scenarios evaluated:", len(oos_results))
print("Mean total cost:", round(float(np.mean(costs)), 3), "DKK/day")
print("Worst total cost:", round(float(np.max(costs)), 3), "DKK/day")

sorted_costs = np.sort(costs)
tail_count = max(1, int(np.ceil(0.10 * len(sorted_costs))))
cvar90 = np.mean(sorted_costs[-tail_count:])

exceedances = [row["exceedance_kWh"] for row in oos_results]
budget_balances = [row["budget_balance_DKK"] for row in oos_results]

print("Median total cost:", round(float(np.median(costs)), 3), "DKK/day")
print("90th percentile cost:", round(float(np.quantile(costs, 0.90)), 3), "DKK/day")
print("CVaR 90% cost:", round(float(cvar90), 3), "DKK/day")
print(
    "Scenarios with cap exceedance:",
    sum(value > 1e-6 for value in exceedances),
    "of",
    len(exceedances),
)
print("Mean cap exceedance:", round(float(np.mean(exceedances)), 3), "kWh")
print(
    "Scenarios with manager budget deficit:",
    sum(value < -1e-6 for value in budget_balances),
    "of",
    len(budget_balances),
)
print("Members violating expected IR out of sample:", ir_summary["members_violating_expected_ir"], "of", len(ir_benchmark))
print("Total out-of-sample expected IR slack:", round(ir_summary["total_expected_ir_slack_DKK_per_day"], 3), "DKK/day")

print("Prices loaded:", len(prices))
print("Evaluation scenarios:", len(out_of_sample))
print("Evaluation seed:", evaluation_seed)
print("C1 theta in the first test scenario:",
      out_of_sample[0]["theta"]["profile"]["C1"])
