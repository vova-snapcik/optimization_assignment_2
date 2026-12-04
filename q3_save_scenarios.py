"""Save the exact Q3 training and test draws for reproducibility."""

import csv
import json
from pathlib import Path

from src.data_loader import load_community
from src import scenario_generation as sg


PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_DIR / "results" / "Q3"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

com = load_community("base", day="d1")
app = com.raw["appliance_params"]
community = com.raw["params"]
rules = sg.load_json("preference_uncertainty_params.json")

scenario_sets = [
    ("in_sample_N3_seed42", 3, 42),
    ("in_sample_N5_seed42", 5, 42),
    ("in_sample_N10_seed42", 10, 42),
    ("out_of_sample_N100_seed2026", 100, 2026),
]

for label, n_scenarios, seed in scenario_sets:
    scenarios = sg.draw_preference_scenarios(
        app,
        community,
        rules,
        n=n_scenarios,
        seed=seed,
    )
    output_path = RESULTS_DIR / f"scenarios_{label}.csv"
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "scenario",
                "probability",
                "consumer_id",
                "profile_theta",
                "cL_theta",
                "profile_draw_index",
                "cL_draw_index",
                "load_id",
                "daily_minimum_kWh",
                "reference_load_capacity_factor",
            ],
        )
        writer.writeheader()
        for scenario in scenarios:
            for consumer in community["consumers"]:
                cid = consumer["consumer_id"]
                appliance_data = scenario["members"][cid]
                load = next(
                    appliance_data[aid]
                    for aid in consumer["list_appliances"]
                    if aid in appliance_data and "load_id" in appliance_data[aid]
                )
                index = scenario["index"]
                writer.writerow(
                    {
                        "scenario": scenario["id"],
                        "probability": scenario["probability"],
                        "consumer_id": cid,
                        "profile_theta": scenario["theta"]["profile"][cid],
                        "cL_theta": scenario["theta"]["cL"][cid],
                        "profile_draw_index": index[("profile", cid)],
                        "cL_draw_index": index[("cL", cid)],
                        "load_id": load["load_id"],
                        "daily_minimum_kWh": load["min_total_energy_per_day_kWh"],
                        "reference_load_capacity_factor": json.dumps(
                            load["reference_load_capacity_factor"]
                        ),
                    }
                )
    print(f"Saved {len(scenarios)} scenarios to {output_path}")
