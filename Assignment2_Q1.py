#!/usr/bin/env python
# coding: utf-8

# # Assignment 2: Q1

# ### Verify the folder

# In[48]:


from pathlib import Path

# Get the folder where Jupyter is currently running
project_dir = Path.cwd()

print("Current folder:", project_dir)

# Check that the necessary folders and files exist
required_items = ["data", "src", "results", "main.py"]

for item in required_items:
    path = project_dir / item
    print(f"{item}: {'Found' if path.exists() else 'NOT FOUND'}")


# In[49]:


import sys

# Add the project folder to Python's import path
sys.path.insert(0, str(project_dir))

# Import the supplied data-loading function
from src.data_loader import load_community

print("Data loader imported successfully!")


# In[50]:


# Load the base community for day 1
com = load_community("base", day="d1")

print("Base-case data loaded successfully!")
print(com.summary())


# In[51]:


from pathlib import Path

# Main results folder (create only if it does not exist)
results_folder = Path("results")
results_folder.mkdir(exist_ok=True)

# Q1 folder inside results
q1_folder = results_folder / "Q1"

# Model folders
model_folders = [
    "Reference_Model",
    "Individual_Contract_Model",
    "Community_Contract_Model",
    "Sensitivity_Analysis",
    "Settlement_Analysis"
]

# Create folder structure
for folder in model_folders:
    (q1_folder / folder / "Plots").mkdir(parents=True, exist_ok=True)
    (q1_folder / folder / "Tables").mkdir(parents=True, exist_ok=True)

print("Q1 folder structure created successfully!")

# Display structure
for folder in model_folders:
    print(f"\nresults/Q1/{folder}/")
    print("    Plots/")
    print("    Tables/")


# ## Reference Model (R)

# In[52]:


import gurobipy as gp
from gurobipy import GRB
import numpy as np
import pandas as pd

# ============================================================
# FOLDER PATHS FOR QUESTION 1
# ============================================================

q1_folder = Path("results") / "Q1"

reference_plots = q1_folder / "Reference_Model" / "Plots"
reference_tables = q1_folder / "Reference_Model" / "Tables"

reference_plots.mkdir(parents=True, exist_ok=True)
reference_tables.mkdir(parents=True, exist_ok=True)

# ============================================================
# 1. LOAD ASSIGNMENT 2 BASE CASE
# ============================================================

com = load_community("base", day="d1")

members = com.members
I = [member.consumer_id for member in members]
T = list(range(24))
H = len(T)

member_data = {member.consumer_id: member for member in members}
battery_members = [
    i for i in I if member_data[i].has_battery
]

# ============================================================
# 2. CREATE GUROBI MODEL
# ============================================================

model = gp.Model("Reference_Model_R")

# Decision variables
L = model.addVars(I, T, lb=0, name="Load")
PV = model.addVars(I, T, lb=0, name="PV")
P_imp = model.addVars(I, T, lb=0, name="Import")
P_exp = model.addVars(I, T, lb=0, name="Export")
x = model.addVars(I, T, lb=0, name="AbsoluteDeviation")

# Battery variables only for consumers who own a battery
battery_hours = [(i, t) for i in battery_members for t in T]
battery_soc_hours = [
    (i, t) for i in battery_members for t in range(H + 1)
]

P_ch = model.addVars(battery_hours, lb=0, name="Charge")
P_dis = model.addVars(battery_hours, lb=0, name="Discharge")
SOC = model.addVars(battery_soc_hours, lb=0, name="SOC")

# ============================================================
# 3. OBJECTIVE FUNCTION
# ============================================================

# Maximize total consumer welfare (negative total cost)
objective = gp.quicksum(
    -member_data[i].linear_disutility * x[i, t]
    -member_data[i].pv_marginal_cost * PV[i, t]
    -(member_data[i].energy_price[t]
      + member_data[i].import_tariff) * P_imp[i, t]
    +(member_data[i].energy_price[t]
      - member_data[i].export_tariff) * P_exp[i, t]
    for i in I for t in T
)

model.setObjective(objective, GRB.MAXIMIZE)

# ============================================================
# 4. CONSTRAINTS
# ============================================================

for i in I:
    data = member_data[i]

    for t in T:

        # 4.1 Power balance
        if data.has_battery:
            model.addConstr(
                PV[i, t] + P_imp[i, t] + P_dis[i, t]
                == L[i, t] + P_exp[i, t] + P_ch[i, t],
                name=f"PowerBalance_{i}_{t}"
            )
        else:
            model.addConstr(
                PV[i, t] + P_imp[i, t]
                == L[i, t] + P_exp[i, t],
                name=f"PowerBalance_{i}_{t}"
            )

        # 4.2 Flexible load bounds
        model.addConstr(
            L[i, t] >= data.load_lower_kWh[t],
            name=f"LoadLower_{i}_{t}"
        )

        model.addConstr(
            L[i, t] <= data.load_upper_kWh[t],
            name=f"LoadUpper_{i}_{t}"
        )

        # 4.3 Absolute deviation from reference load
        model.addConstr(
            x[i, t] >= L[i, t] - data.reference_load[t],
            name=f"DeviationPositive_{i}_{t}"
        )

        model.addConstr(
            x[i, t] >= data.reference_load[t] - L[i, t],
            name=f"DeviationNegative_{i}_{t}"
        )

        # 4.4 PV availability
        model.addConstr(
            PV[i, t] <= data.pv_available[t],
            name=f"PVAvailability_{i}_{t}"
        )

        # 4.5 Battery constraints
        if data.has_battery:

            model.addConstr(
                P_ch[i, t] <= data.battery_max_charge_kW,
                name=f"MaxCharge_{i}_{t}"
            )

            model.addConstr(
                P_dis[i, t] <= data.battery_max_discharge_kW,
                name=f"MaxDischarge_{i}_{t}"
            )

            model.addConstr(
                SOC[i, t + 1]
                == SOC[i, t]
                + data.battery_charging_efficiency * P_ch[i, t]
                - P_dis[i, t] / data.battery_discharging_efficiency,
                name=f"BatteryBalance_{i}_{t}"
            )

            model.addConstr(
                SOC[i, t] <= data.battery_capacity_kWh,
                name=f"MaxSOC_{i}_{t}"
            )

    # 4.6 Minimum daily energy consumption
    model.addConstr(
        gp.quicksum(L[i, t] for t in T)
        >= data.min_daily_energy_kWh,
        name=f"MinimumDailyEnergy_{i}"
    )

    # 4.7 Battery initial and final state of charge
    if data.has_battery:

        initial_soc = data.battery_initial_soc_kWh

        model.addConstr(
            SOC[i, 0] == initial_soc,
            name=f"InitialSOC_{i}"
        )

        # Modelling assumption: cyclic daily battery operation
        model.addConstr(
            SOC[i, H] == initial_soc,
            name=f"FinalSOC_{i}"
        )

        model.addConstr(
            SOC[i, H] <= data.battery_capacity_kWh,
            name=f"FinalSOCBound_{i}"
        )

# ============================================================
# 5. SOLVE THE MODEL
# ============================================================

model.Params.OutputFlag = 1
model.optimize()

# ============================================================
# 6. DISPLAY RESULTS
# ============================================================

if model.Status == GRB.OPTIMAL:

    print("\nREFERENCE MODEL R: OPTIMAL SOLUTION")
    print("------------------------------------")
    print(f"Total objective value: {model.ObjVal:.2f} DKK")

    results = []

    for i in I:
        results.append({
            "Consumer": i,
            "Daily load (kWh)": sum(L[i, t].X for t in T),
            "Daily PV (kWh)": sum(PV[i, t].X for t in T),
            "Daily import (kWh)": sum(P_imp[i, t].X for t in T),
            "Daily export (kWh)": sum(P_exp[i, t].X for t in T),
            "Total deviation (kWh)": sum(x[i, t].X for t in T)
        })

    results_df = pd.DataFrame(results)
    # Save result tables
    results_df.to_csv(
        reference_tables / "R_Consumer_Results.csv",
        index=False
    )
    display(results_df.round(3))

    # Aggregate community imports
    community_import = {
        t: sum(P_imp[i, t].X for i in I)
        for t in T
    }

    total_import = sum(community_import.values())
    peak_import = max(community_import.values())

    print("\nCOMMUNITY RESULTS")
    print("-----------------")
    print(f"Total daily grid import: {total_import:.2f} kWh")
    print(f"Peak hourly community import: {peak_import:.2f} kW")

    # Compare imports with the DSO capacity limit.
    # This is a diagnostic only; the limit is NOT imposed in R.
    capacity = com.contract.capacity_limit_kW

    exceedance = {
        t: max(0, community_import[t] - capacity[t])
        for t in T
    }

    print(f"DSO capacity limit (d1): {capacity[0]:.2f} kW")
    print(
        "Hours exceeding DSO capacity:",
        sum(1 for t in T if exceedance[t] > 1e-6)
    )
    print(
        "Total hourly exceedance:",
        f"{sum(exceedance.values()):.2f} kWh"
    )

    hourly_results = pd.DataFrame({
        "Hour": T,
        "Community import (kW)": [
            community_import[t] for t in T
        ],
        "DSO capacity (kW)": capacity,
        "Exceedance (kW)": [
            exceedance[t] for t in T
        ]
    })

    hourly_results.to_csv(
        reference_tables / "R_Hourly_Results.csv",
        index=False
    )

    display(hourly_results.round(3))

else:
    print("The model did not reach an optimal solution.")
    print("Gurobi status:", model.Status)


# ### Comparison table

# In[53]:


# Reference values for day d1
reference = {
    "Total daily cost (DKK)": 398.24,
    "Total daily grid import (kWh)": 173.4,
    "Peak community import (kW)": 27.6,
    "Total capacity exceedance (kWh)": 66.5,
    "DSO capacity limit (kW)": 9.39,
    "Hours exceeding capacity": 9
}

# Results from Gurobi model
gurobi_results = {
    "Total daily cost (DKK)": -model.ObjVal,
    "Total daily grid import (kWh)": sum(community_import.values()),
    "Peak community import (kW)": max(community_import.values()),
    "Total capacity exceedance (kWh)": sum(exceedance.values()),
    "DSO capacity limit (kW)": float(capacity[0]),
    "Hours exceeding capacity": sum(
        1 for t in T if exceedance[t] > 1e-6
    )
}

# Calculate errors
comparison = []

for measure, ref_value in reference.items():
    model_value = gurobi_results[measure]
    absolute_error = abs(model_value - ref_value)
    percentage_error = absolute_error / abs(ref_value) * 100

    comparison.append({
        "Measure": measure,
        "Reference value": ref_value,
        "Model result": model_value,
        "Absolute error": absolute_error,
        "Percentage error (%)": percentage_error
    })

comparison_df = pd.DataFrame(comparison)

comparison_df.to_csv(
    reference_tables / "Comparison_with_R_ref.csv",
    index=False
)

display(comparison_df.round(3))


# ## Individual Contact model (I)

# ### Model R and I comparison

# In[54]:


import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import gurobipy as gp
from gurobipy import GRB


# ================================================================
# 1. LOAD ASSIGNMENT 2 BASE CASE
# ================================================================

PROJECT_DIR = Path.cwd()

# Find the extracted starter-package folder if needed
if not (PROJECT_DIR / "src" / "data_loader.py").exists():
    matches = list(PROJECT_DIR.glob("**/src/data_loader.py"))

    if not matches:
        raise FileNotFoundError(
            "Could not find src/data_loader.py. "
            "Set PROJECT_DIR to the extracted starter-package folder."
        )

    PROJECT_DIR = matches[0].parent.parent

# Define output folders
results_folder = PROJECT_DIR / "results" / "Q1" / "Individual_Contract_Model"

plots_folder = results_folder / "Plots"
tables_folder = results_folder / "Tables"

# Create folders automatically if they do not exist
plots_folder.mkdir(parents=True, exist_ok=True)
tables_folder.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(PROJECT_DIR))

from src.data_loader import load_community

com = load_community("base", day="d1")

members = com.members
I = [member.consumer_id for member in members]
T = list(range(24))
H = len(T)

member_data = {
    member.consumer_id: member for member in members
}

battery_members = [
    i for i in I if member_data[i].has_battery
]

beta = com.contract.tariff_discount_ratio
alpha = com.contract.penalty_DKK_per_kWh

community_cap = np.asarray(
    com.contract.capacity_limit_kW,
    dtype=float
)

print(com.summary())

# ================================================================
# 3. SOLVE ORIGINAL COMBINED MODEL R
# ================================================================

def solve_reference_model_R():

    model = gp.Model("Reference_Model_R")
    model.Params.OutputFlag = 0

    # ------------------------------------------------
    # Decision variables
    # ------------------------------------------------

    L = model.addVars(
        I, T, lb=0, name="Load"
    )

    PV = model.addVars(
        I, T, lb=0, name="PV"
    )

    P_imp = model.addVars(
        I, T, lb=0, name="Import"
    )

    P_exp = model.addVars(
        I, T, lb=0, name="Export"
    )

    x = model.addVars(
        I, T, lb=0, name="AbsoluteDeviation"
    )

    battery_hours = [
        (i, t) for i in battery_members for t in T
    ]

    battery_soc_hours = [
        (i, t) for i in battery_members
        for t in range(H + 1)
    ]

    P_ch = model.addVars(
        battery_hours, lb=0, name="Charge"
    )

    P_dis = model.addVars(
        battery_hours, lb=0, name="Discharge"
    )

    SOC = model.addVars(
        battery_soc_hours, lb=0, name="SOC"
    )

    # ------------------------------------------------
    # Objective function
    # Same as the original Model R
    # ------------------------------------------------

    objective = gp.quicksum(
        -member_data[i].linear_disutility * x[i, t]
        -member_data[i].pv_marginal_cost * PV[i, t]
        -(member_data[i].energy_price[t]
          + member_data[i].import_tariff) * P_imp[i, t]
        +(member_data[i].energy_price[t]
          - member_data[i].export_tariff) * P_exp[i, t]
        for i in I for t in T
    )

    model.setObjective(objective, GRB.MAXIMIZE)

    # ------------------------------------------------
    # Constraints
    # ------------------------------------------------

    for i in I:

        data = member_data[i]

        for t in T:

            # Power balance
            if data.has_battery:

                model.addConstr(
                    PV[i, t] + P_imp[i, t] + P_dis[i, t]
                    == L[i, t] + P_exp[i, t] + P_ch[i, t],
                    name=f"PowerBalance_{i}_{t}"
                )

            else:

                model.addConstr(
                    PV[i, t] + P_imp[i, t]
                    == L[i, t] + P_exp[i, t],
                    name=f"PowerBalance_{i}_{t}"
                )

            # Flexible load bounds
            model.addConstr(
                L[i, t] >= data.load_lower_kWh[t],
                name=f"LoadLower_{i}_{t}"
            )

            model.addConstr(
                L[i, t] <= data.load_upper_kWh[t],
                name=f"LoadUpper_{i}_{t}"
            )

            # Absolute deviation from reference load
            model.addConstr(
                x[i, t] >= L[i, t] - data.reference_load[t],
                name=f"DeviationPositive_{i}_{t}"
            )

            model.addConstr(
                x[i, t] >= data.reference_load[t] - L[i, t],
                name=f"DeviationNegative_{i}_{t}"
            )

            # PV availability
            model.addConstr(
                PV[i, t] <= data.pv_available[t],
                name=f"PVAvailability_{i}_{t}"
            )

            # Battery constraints
            if data.has_battery:

                model.addConstr(
                    P_ch[i, t] <= data.battery_max_charge_kW,
                    name=f"MaxCharge_{i}_{t}"
                )

                model.addConstr(
                    P_dis[i, t] <= data.battery_max_discharge_kW,
                    name=f"MaxDischarge_{i}_{t}"
                )

                model.addConstr(
                    SOC[i, t + 1]
                    == SOC[i, t]
                    + data.battery_charging_efficiency * P_ch[i, t]
                    - P_dis[i, t] / data.battery_discharging_efficiency,
                    name=f"BatteryBalance_{i}_{t}"
                )

                model.addConstr(
                    SOC[i, t] <= data.battery_capacity_kWh,
                    name=f"MaxSOC_{i}_{t}"
                )

        # Minimum daily energy consumption
        model.addConstr(
            gp.quicksum(L[i, t] for t in T)
            >= data.min_daily_energy_kWh,
            name=f"MinimumDailyEnergy_{i}"
        )

        # Initial and final battery SOC
        if data.has_battery:

            initial_soc = data.battery_initial_soc_kWh

            model.addConstr(
                SOC[i, 0] == initial_soc,
                name=f"InitialSOC_{i}"
            )

            # Cyclic daily battery operation
            model.addConstr(
                SOC[i, H] == initial_soc,
                name=f"FinalSOC_{i}"
            )

            model.addConstr(
                SOC[i, H] <= data.battery_capacity_kWh,
                name=f"FinalSOCBound_{i}"
            )

    # ------------------------------------------------
    # Solve Model R
    # ------------------------------------------------

    model.optimize()

    if model.Status != GRB.OPTIMAL:
        raise RuntimeError(
            f"Model R did not reach optimality. "
            f"Gurobi status: {model.Status}"
        )

    print("\nMODEL R: ORIGINAL COMBINED MODEL SOLVED")
    print("----------------------------------------")
    print(f"Total objective value: {model.ObjVal:.6f} DKK")

    # ------------------------------------------------
    # Extract results in the same format as Model I
    # ------------------------------------------------

    results = {}

    for i in I:

        data = member_data[i]

        load_values = np.array([
            L[i, t].X for t in T
        ])

        pv_values = np.array([
            PV[i, t].X for t in T
        ])

        import_values = np.array([
            P_imp[i, t].X for t in T
        ])

        export_values = np.array([
            P_exp[i, t].X for t in T
        ])

        deviation_values = np.array([
            x[i, t].X for t in T
        ])

        if data.has_battery:

            charge_values = np.array([
                P_ch[i, t].X for t in T
            ])

            discharge_values = np.array([
                P_dis[i, t].X for t in T
            ])

            soc_values = np.array([
                SOC[i, t].X for t in range(H + 1)
            ])

        else:

            charge_values = np.zeros(H)
            discharge_values = np.zeros(H)
            soc_values = None

        # Cost components
        deviation_cost = (
            data.linear_disutility * deviation_values.sum()
        )

        pv_cost = (
            data.pv_marginal_cost * pv_values.sum()
        )

        energy_import_cost = np.dot(
            data.energy_price, import_values
        )

        import_tariff_cost = (
            data.import_tariff * import_values.sum()
        )

        energy_export_revenue = np.dot(
            data.energy_price, export_values
        )

        export_tariff_cost = (
            data.export_tariff * export_values.sum()
        )

        net_cost = (
            deviation_cost
            + pv_cost
            + energy_import_cost
            + import_tariff_cost
            + export_tariff_cost
            - energy_export_revenue
        )

        results[i] = {
            "consumer_id": i,
            "objective": -net_cost,
            "load": load_values,
            "pv": pv_values,
            "import": import_values,
            "export": export_values,
            "charge": charge_values,
            "discharge": discharge_values,
            "soc": soc_values,
            "import_below": None,
            "import_above": None,
            "individual_cap": None,
            "net_cost": net_cost,
            "deviation_cost": deviation_cost,
            "pv_cost": pv_cost,
            "energy_import_cost": energy_import_cost,
            "import_tariff_cost": import_tariff_cost,
            "energy_export_revenue": energy_export_revenue,
            "export_tariff_cost": export_tariff_cost,
            "penalty_cost": 0.0,
            "individual_exceedance": 0.0
        }

    # Check extracted costs against the Gurobi objective
    total_extracted_cost = sum(
        results[i]["net_cost"] for i in I
    )

    if abs(total_extracted_cost + model.ObjVal) > 1e-5:
        raise AssertionError(
            "Extracted Model R costs do not match the Gurobi objective."
        )

    model.dispose()

    return results


# ================================================================
# 4. SOLVE MODEL I: INDIVIDUAL CONTRACTS
# ================================================================

def solve_one_consumer(
    data,
    model_type,
    individual_cap=None,
    beta=0.0,
    alpha=0.0
):

    n = data.n_hours
    hours = range(n)

    model = gp.Model(
        f"Model_{model_type}_{data.consumer_id}"
    )

    model.Params.OutputFlag = 0

    # ------------------------------------------------
    # Decision variables
    # ------------------------------------------------

    load = model.addVars(
        hours, lb=0, name="load"
    )

    deviation = model.addVars(
        hours, lb=0, name="deviation"
    )

    pv = model.addVars(
        hours,
        lb=0,
        ub=data.pv_available.tolist(),
        name="pv"
    )

    imp = model.addVars(
        hours, lb=0, name="import"
    )

    exp = model.addVars(
        hours, lb=0, name="export"
    )

    # Battery variables
    if data.has_battery:

        max_charge = data.battery_max_charge_kW
        max_discharge = data.battery_max_discharge_kW

    else:

        max_charge = 0.0
        max_discharge = 0.0

    charge = model.addVars(
        hours, lb=0, ub=max_charge, name="charge"
    )

    discharge = model.addVars(
        hours, lb=0, ub=max_discharge, name="discharge"
    )

    if data.has_battery:

        soc = model.addVars(
            range(n + 1),
            lb=0,
            ub=data.battery_capacity_kWh,
            name="soc"
        )

    # ------------------------------------------------
    # Model I import split variables
    # ------------------------------------------------

    if model_type == "I":

        individual_cap = np.asarray(
            individual_cap, dtype=float
        )

        imp_below = model.addVars(
            hours,
            lb=0,
            ub=individual_cap.tolist(),
            name="import_below_cap"
        )

        imp_above = model.addVars(
            hours,
            lb=0,
            name="import_above_cap"
        )

        model.addConstrs(
            (
                imp[t] == imp_below[t] + imp_above[t]
                for t in hours
            ),
            name="import_split"
        )

    # ------------------------------------------------
    # Common constraints
    # ------------------------------------------------

    # Absolute deviation
    model.addConstrs(
        (
            deviation[t]
            >= load[t] - data.reference_load[t]
            for t in hours
        ),
        name="deviation_positive"
    )

    model.addConstrs(
        (
            deviation[t]
            >= data.reference_load[t] - load[t]
            for t in hours
        ),
        name="deviation_negative"
    )

    # Load bounds
    model.addConstrs(
        (
            load[t] >= data.load_lower_kWh[t]
            for t in hours
        ),
        name="load_lower"
    )

    model.addConstrs(
        (
            load[t] <= data.load_upper_kWh[t]
            for t in hours
        ),
        name="load_upper"
    )

    # Minimum daily energy
    model.addConstr(
        gp.quicksum(load[t] for t in hours)
        >= data.min_daily_energy_kWh,
        name="minimum_daily_energy"
    )

    # Power balance
    model.addConstrs(
        (
            pv[t] + imp[t] + discharge[t]
            == load[t] + exp[t] + charge[t]
            for t in hours
        ),
        name="power_balance"
    )

    # Battery constraints
    if data.has_battery:

        model.addConstr(
            soc[0] == data.battery_initial_soc_kWh,
            name="initial_soc"
        )

        model.addConstrs(
            (
                soc[t + 1]
                == soc[t]
                + data.battery_charging_efficiency * charge[t]
                - discharge[t] / data.battery_discharging_efficiency
                for t in hours
            ),
            name="soc_dynamics"
        )

        model.addConstr(
            soc[n] == data.battery_initial_soc_kWh,
            name="final_soc"
        )

    # ------------------------------------------------
    # Objective function
    # ------------------------------------------------

    objective_terms = []

    for t in hours:

        term = (
            -data.linear_disutility * deviation[t]
            -data.pv_marginal_cost * pv[t]
        )

        if model_type == "I":

            term += (
                -data.energy_price[t] * imp[t]
                -(1 - beta) * data.import_tariff * imp[t]
                -alpha * imp_above[t]
                +data.energy_price[t] * exp[t]
                -(1 - beta) * data.export_tariff * exp[t]
            )

        else:

            raise ValueError(
                "This function is intended for Model I."
            )

        objective_terms.append(term)

    model.setObjective(
        gp.quicksum(objective_terms),
        GRB.MAXIMIZE
    )

    # ------------------------------------------------
    # Solve Model I
    # ------------------------------------------------

    model.optimize()

    if model.Status != GRB.OPTIMAL:
        raise RuntimeError(
            f"Model I optimization failed for "
            f"{data.consumer_id}. Gurobi status: {model.Status}"
        )

    # ------------------------------------------------
    # Extract results
    # ------------------------------------------------

    result = {
        "consumer_id": data.consumer_id,
        "objective": model.ObjVal,
        "load": np.array([load[t].X for t in hours]),
        "pv": np.array([pv[t].X for t in hours]),
        "import": np.array([imp[t].X for t in hours]),
        "export": np.array([exp[t].X for t in hours]),
        "charge": np.array([charge[t].X for t in hours]),
        "discharge": np.array([discharge[t].X for t in hours]),
        "import_below": np.array([
            imp_below[t].X for t in hours
        ]),
        "import_above": np.array([
            imp_above[t].X for t in hours
        ]),
        "individual_cap": individual_cap.copy()
    }

    if data.has_battery:

        result["soc"] = np.array([
            soc[t].X for t in range(n + 1)
        ])

    else:

        result["soc"] = None

    # ------------------------------------------------
    # Calculate cost components
    # ------------------------------------------------

    deviation_cost = (
        data.linear_disutility
        * np.abs(
            result["load"] - data.reference_load
        ).sum()
    )

    pv_cost = (
        data.pv_marginal_cost * result["pv"].sum()
    )

    energy_import_cost = np.dot(
        data.energy_price, result["import"]
    )

    energy_export_revenue = np.dot(
        data.energy_price, result["export"]
    )

    # The contract discount applies to ALL metered imports.
    # The exceedance penalty is charged separately on imports above the cap.
    import_tariff_cost = (
        (1 - beta) * data.import_tariff
        * result["import"].sum()
    )

    export_tariff_cost = (
        (1 - beta) * data.export_tariff
        * result["export"].sum()
    )

    individual_exceedance = (
        result["import_above"].sum()
    )

    penalty_cost = (
        alpha * individual_exceedance
    )

    net_cost = (
        deviation_cost
        + pv_cost
        + energy_import_cost
        + import_tariff_cost
        + export_tariff_cost
        + penalty_cost
        - energy_export_revenue
    )

    result["net_cost"] = net_cost
    result["deviation_cost"] = deviation_cost
    result["pv_cost"] = pv_cost
    result["energy_import_cost"] = energy_import_cost
    result["import_tariff_cost"] = import_tariff_cost
    result["energy_export_revenue"] = energy_export_revenue
    result["export_tariff_cost"] = export_tariff_cost
    result["penalty_cost"] = penalty_cost
    result["individual_exceedance"] = individual_exceedance

    # Check calculated cost against Gurobi objective
    if abs(net_cost + model.ObjVal) > 1e-5:
        raise AssertionError(
            f"Cost/objective mismatch for {data.consumer_id}"
        )

    model.dispose()

    return result


# ================================================================
# 5. SOLVE ALL CONSUMERS UNDER MODEL R AND MODEL I
# ================================================================

# Model R: original combined formulation
results_R = solve_reference_model_R()

# Model I: individual contract formulation
results_I = {}

for member in members:

    cid = member.consumer_id

    print(f"Solving Model I for consumer {cid} ...")

    results_I[cid] = solve_one_consumer(
        data=member,
        model_type="I",
        individual_cap=(
            com.contract.individual_capacity_limit_kW[cid]
        ),
        beta=beta,
        alpha=alpha
    )

print("\nAll Model R and Model I optimization problems solved successfully.")


# ================================================================
# 6. CREATE COMMUNITY IMPORT AND EXPORT PROFILES
# ================================================================

R_import = np.sum(
    [results_R[cid]["import"] for cid in I],
    axis=0
)

I_import = np.sum(
    [results_I[cid]["import"] for cid in I],
    axis=0
)

R_export = np.sum(
    [results_R[cid]["export"] for cid in I],
    axis=0
)

I_export = np.sum(
    [results_I[cid]["export"] for cid in I],
    axis=0
)

# Total exceedance of individual contract caps
I_individual_exceedance = np.sum(
    [results_I[cid]["import_above"] for cid in I],
    axis=0
)

# Physical feeder exceedance
R_feeder_exceedance = np.maximum(
    R_import - community_cap, 0
)

I_feeder_exceedance = np.maximum(
    I_import - community_cap, 0
)


# ================================================================
# 7. COMMUNITY-LEVEL SUMMARY
# ================================================================

def community_metrics(
    results,
    aggregate_import,
    aggregate_export,
    feeder_exceedance,
    model_type
):

    total_cost = sum(
        results[cid]["net_cost"] for cid in I
    )

    if model_type == "I":

        member_exceedance = sum(
            results[cid]["individual_exceedance"]
            for cid in I
        )

        penalty_paid = sum(
            results[cid]["penalty_cost"]
            for cid in I
        )

        # Count consumer-hours above individual capacity limits.
        # Numerical tolerance: 0.0001 kW.
        hours_above_individual_cap = np.sum(
            np.any(
                np.vstack([
                    np.asarray(results_I[cid]["import"])
                    > np.asarray(results_I[cid]["individual_cap"]) + 1e-4
                    for cid in I
                ]),
                axis=0
            )
        )

    else:

        member_exceedance = np.nan
        penalty_paid = 0.0
        hours_above_individual_cap = np.nan

    return {
        "Total net cost (DKK)": total_cost,
        "Daily import (kWh)": aggregate_import.sum(),
        "Daily export (kWh)": aggregate_export.sum(),
        "Peak import (kW)": aggregate_import.max(),

        # Count community hours above the feeder cap.
        # Numerical tolerance: 0.0001 kW.
        "Hours above feeder cap": int(
            np.sum(
                aggregate_import > community_cap + 1e-4
            )
        ),

        "Hours above individual cap": hours_above_individual_cap,

        "Community feeder exceedance (kWh)": (
            feeder_exceedance.sum()
        ),

        "Individual contract exceedance (kWh)": (
            member_exceedance
        ),

        "Penalty paid (DKK)": penalty_paid
    }


summary_R = community_metrics(
    results_R,
    R_import,
    R_export,
    R_feeder_exceedance,
    "R"
)

summary_I = community_metrics(
    results_I,
    I_import,
    I_export,
    I_feeder_exceedance,
    "I"
)

community_summary = pd.DataFrame(
    [summary_R, summary_I],
    index=["Model R", "Model I"]
)

print("\n================ COMMUNITY SUMMARY ================")
display(community_summary.round(3))


# ================================================================
# 8. INDIVIDUAL CONSUMER RESULTS
# ================================================================

individual_rows = []

for member in members:

    cid = member.consumer_id

    r = results_R[cid]
    i = results_I[cid]

    individual_cap = (
        com.contract.individual_capacity_limit_kW[cid]
    )

    # Calculate contract share from the supplied capacity limits
    contract_share = (
        individual_cap[0] / community_cap[0]
        if community_cap[0] != 0 else np.nan
    )

    individual_rows.append({

        "Consumer": cid,
        "Type": member.archetype,
        "Disutility slope": member.linear_disutility,
        "Contract share": contract_share,
        "Individual cap (kW)": individual_cap[0],

        "R cost (DKK)": r["net_cost"],
        "I cost (DKK)": i["net_cost"],

        "Saving vs R (DKK)": (
            r["net_cost"] - i["net_cost"]
        ),

        "R import (kWh)": r["import"].sum(),
        "I import (kWh)": i["import"].sum(),
        "I export (kWh)": i["export"].sum(),

        "I exceedance (kWh)": (
            i["individual_exceedance"]
        ),

        "I penalty (DKK)": i["penalty_cost"]
    })

individual_summary = pd.DataFrame(individual_rows)

print("\n================ INDIVIDUAL CONSUMER RESULTS ================")
display(individual_summary.round(3))


# ================================================================
# 9. VALIDATE MODEL R AGAINST PROVIDED BENCHMARK
# ================================================================

reference = com.contract.reference_model_R

validation = pd.DataFrame({

    "Provided reference": [
        reference["cost_DKK"],
        reference["daily_import_kWh"],
        reference["peak_import_kW"],
        reference["exceedance_kWh"]
    ],

    "Our Model R": [
        summary_R["Total net cost (DKK)"],
        summary_R["Daily import (kWh)"],
        summary_R["Peak import (kW)"],
        summary_R["Community feeder exceedance (kWh)"]
    ]

}, index=[
    "Daily cost (DKK)",
    "Daily import (kWh)",
    "Peak import (kW)",
    "Feeder exceedance (kWh)"
])

validation["Absolute difference"] = (
    validation["Our Model R"]
    - validation["Provided reference"]
).abs()

print("\n================ MODEL R VALIDATION ================")
display(validation.round(4))


# ================================================================
# 10. CHECK THE IMPORT SPLIT IN MODEL I
# ================================================================

split_errors = []

for cid in I:

    actual_import = results_I[cid]["import"]
    below = results_I[cid]["import_below"]
    above = results_I[cid]["import_above"]
    cap = results_I[cid]["individual_cap"]

    expected_below = np.minimum(
        actual_import, cap
    )

    expected_above = np.maximum(
        actual_import - cap, 0
    )

    split_errors.append(
        max(
            np.max(np.abs(below - expected_below)),
            np.max(np.abs(above - expected_above))
        )
    )

maximum_split_error = max(split_errors)

print(
    "\nMaximum import-split error:",
    f"{maximum_split_error:.8f} kWh"
)

if maximum_split_error < 1e-5:

    print("Import split check PASSED.")

else:

    print("WARNING: Import split differs from the expected split.")


# ================================================================
# 11. HOURLY RESULTS TABLE
# ================================================================

hourly_results = pd.DataFrame({

    "Hour": np.arange(24),

    "DSO cap (kW)": community_cap,

    "R import (kW)": R_import,
    "I import (kW)": I_import,

    "R feeder exceedance (kW)": R_feeder_exceedance,
    "I feeder exceedance (kW)": I_feeder_exceedance,

    "I individual exceedance (kW)": (
        I_individual_exceedance
    ),

    "R export (kW)": R_export,
    "I export (kW)": I_export

})

print("\n================ HOURLY IMPORT RESULTS ================")
display(hourly_results.round(3))


# ================================================================
# 12. PLOT 1: AGGREGATED IMPORT UNDER R AND I
# ================================================================

plt.figure(figsize=(12, 5))

plt.plot(
    np.arange(24),
    R_import,
    marker="o",
    label="Model R - No contract"
)

plt.plot(
    np.arange(24),
    I_import,
    marker="s",
    label="Model I - Individual contracts"
)

plt.plot(
    np.arange(24),
    community_cap,
    linestyle="--",
    label="DSO capacity limit"
)

plt.xlabel("Hour")
plt.ylabel("Aggregated gross import (kW)")
plt.title("Community import: Model R versus Model I")
plt.xticks(np.arange(24))
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig(
    plots_folder / "community_import_R_vs_I.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ================================================================
# 13. PLOT 2: INDIVIDUAL CONSUMER COST COMPARISON
# ================================================================

plot_data = individual_summary.set_index("Consumer")[
    ["R cost (DKK)", "I cost (DKK)"]
]

plot_data.plot(
    kind="bar",
    figsize=(13, 5)
)

plt.xlabel("Consumer")
plt.ylabel("Daily net cost (DKK)")
plt.title("Individual consumer costs: Model R versus Model I")
plt.xticks(rotation=45)
plt.grid(axis="y")
plt.tight_layout()

plt.savefig(
    plots_folder / "individual_consumer_costs_R_vs_I.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ================================================================
# 14. MODEL I: INDIVIDUAL CONSUMER EXCEEDANCE PLOT
# ================================================================

consumer_ids = list(results_I.keys())

I_exceedance = [
    results_I[cid]["individual_exceedance"]
    for cid in consumer_ids
]

plt.figure(figsize=(13, 6))
plt.bar(consumer_ids, I_exceedance)

plt.xlabel("Consumer")
plt.ylabel("Total exceedance (kWh)")
plt.title("Individual Consumer Exceedance - Model I")
plt.xticks(rotation=45)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    plots_folder / "individual_consumer_exceedance_Model_I.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()


# ================================================================
# 15. MODEL I: CONSUMER COST BY ASSET TYPE
# ================================================================

asset_groups = {
    "No DER": ["C1", "C2", "C3", "C4"],
    "PV_01_S": ["C1_PV", "C2_PV", "C3_PV", "C4_PV"],
    "BAT_01_S": ["C1_B", "C2_B", "C3_B", "C4_B"],
    "PV_01_S + BAT_01_S": [
        "C1_PVB", "C2_PVB", "C3_PVB", "C4_PVB"
    ]
}

# Check that the consumer IDs in the asset groups match the loaded data.
missing_consumers = sorted({
    cid
    for consumer_ids_in_group in asset_groups.values()
    for cid in consumer_ids_in_group
    if cid not in results_I
})

if missing_consumers:
    raise KeyError(
        "The asset_groups list contains consumer IDs that are not present "
        f"in the loaded data: {missing_consumers}. "
        "Update asset_groups to match the consumer IDs printed by the loader."
    )

cost_data = []

for asset_type, group_consumer_ids in asset_groups.items():

    consumer_costs = [
        results_I[cid]["net_cost"]
        for cid in group_consumer_ids
    ]

    consumer_penalties = [
        results_I[cid]["penalty_cost"]
        for cid in group_consumer_ids
    ]

    cost_data.append({
        "Asset Type": asset_type,
        "Total Consumer Cost (DKK)": sum(consumer_costs),
        "Average Consumer Cost (DKK)": (
            sum(consumer_costs) / len(group_consumer_ids)
        ),
        "Total Penalty (DKK)": sum(consumer_penalties),
        "Average Penalty (DKK)": (
            sum(consumer_penalties) / len(group_consumer_ids)
        )
    })

cost_by_asset_type = pd.DataFrame(cost_data).round(3)

print("\\nModel I - Consumer Cost by Asset Type")
display(cost_by_asset_type)

cost_by_asset_type.to_csv(
    tables_folder / "consumer_cost_by_asset_type_Model_I.csv",
    index=False
)


# ================================================================
# 16. MODEL I: INDIVIDUAL CONSUMER COST PLOT
# ================================================================

consumer_ids = list(results_I.keys())

consumer_costs = [
    results_I[cid]["net_cost"]
    for cid in consumer_ids
]

plt.figure(figsize=(13, 6))
bars = plt.bar(consumer_ids, consumer_costs, color="coral")

plt.xlabel("Consumer")
plt.ylabel("Consumer Cost (DKK)")
plt.title("Model I - Individual Consumer Cost")

for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height,
        f"{height:.1f}",
        ha="center",
        va="bottom",
        fontsize=8
    )

plt.xticks(rotation=45)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    plots_folder / "individual_consumer_cost_Model_I.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()


# ================================================================
# 17. SAVE RESULTS
# ================================================================

community_summary.to_csv(
    tables_folder / "model_R_vs_I_community_summary.csv"
)

individual_summary.to_csv(
    tables_folder / "model_R_vs_I_individual_summary.csv",
    index=False
)

hourly_results.to_csv(
    tables_folder / "model_R_vs_I_hourly_results.csv",
    index=False
)

validation.to_csv(
    tables_folder / "model_R_validation.csv"
)

print("\n================================================")
print("ALL RESULTS SAVED SUCCESSFULLY")
print("================================================")

print("\nPlots saved in:")
print(plots_folder)

print("\nTables saved in:")
print(tables_folder)

print("\nModel R objective:", f"{sum(results_R[cid]['objective'] for cid in I):.6f}")
print("Model I objective:", f"{sum(results_I[cid]['objective'] for cid in I):.6f}")


# ### Model R and C comparison

# In[55]:


import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import gurobipy as gp
from gurobipy import GRB
from IPython.display import display

# ------------------------------------------------
# 0. FIND STARTER PACKAGE AND LOAD COMMUNITY DATA
# ------------------------------------------------

possible_roots = [
    Path.cwd(),
    Path.cwd() / "Starter code and data (Python) - Q3 only",
    Path("/mnt/data/Starter code and data (Python) - Q3 only")
]

ROOT = None

for path in possible_roots:
    if (path / "src" / "data_loader.py").exists():
        ROOT = path
        break

if ROOT is None:
    for path in Path.cwd().rglob("data_loader.py"):
        if path.parent.name == "src":
            ROOT = path.parent.parent
            break

if ROOT is None:
    raise FileNotFoundError(
        "Could not find src/data_loader.py. "
        "Extract the Assignment 2 starter package first."
    )

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_loader import load_community

com = load_community("base", day="d1")

members = com.members
I = [m.consumer_id for m in members]
T = list(range(len(com.energy_price)))
H = len(T)

# Contract parameters
beta = com.contract.tariff_discount_ratio
alpha = com.contract.penalty_DKK_per_kWh
cap = np.asarray(com.contract.capacity_limit_kW, dtype=float)

tau_imp = com.import_tariff
tau_exp = com.export_tariff
price = np.asarray(com.energy_price, dtype=float)

# Output folders
RESULTS_DIR = ROOT / "results" / "Q1" / "Community_Contract_Model"
PLOTS_DIR = RESULTS_DIR / "Plots"
TABLES_DIR = RESULTS_DIR / "Tables"

PLOTS_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)

print(com.summary())
print("\nModel C parameters:")
print(f"Tariff discount: {beta:.2f}")
print(f"Penalty rate: {alpha:.2f} DKK/kWh")
print(f"Community capacity: {cap[0]:.3f} kW")

# ------------------------------------------------
# 1. FUNCTION TO CREATE MEMBER OPERATING VARIABLES
# ------------------------------------------------

def create_member_variables(model, members, T):
    """Create individual load, PV and battery variables."""

    ell = {}
    pv = {}
    x = {}
    p_ch = {}
    p_dis = {}
    soc = {}

    for member in members:
        i = member.consumer_id

        for t in T:
            ell[i, t] = model.addVar(
                lb=float(member.load_lower_kWh[t]),
                ub=float(member.load_upper_kWh[t]),
                name=f"Load_{i}_{t}"
            )

            pv[i, t] = model.addVar(
                lb=0,
                ub=float(member.pv_available[t]),
                name=f"PV_{i}_{t}"
            )

            x[i, t] = model.addVar(
                lb=0,
                name=f"Deviation_{i}_{t}"
            )

        if member.has_battery:
            for t in T:
                p_ch[i, t] = model.addVar(
                    lb=0,
                    ub=member.battery_max_charge_kW,
                    name=f"Charge_{i}_{t}"
                )

                p_dis[i, t] = model.addVar(
                    lb=0,
                    ub=member.battery_max_discharge_kW,
                    name=f"Discharge_{i}_{t}"
                )

            for t in range(H + 1):
                soc[i, t] = model.addVar(
                    lb=0,
                    ub=member.battery_capacity_kWh,
                    name=f"SOC_{i}_{t}"
                )

    model.update()

    return ell, pv, x, p_ch, p_dis, soc


# ------------------------------------------------
# 2. COMMON MEMBER CONSTRAINTS
# ------------------------------------------------

def add_member_constraints(model, members, T, ell, pv, x,
                           p_ch, p_dis, soc):

    for member in members:
        i = member.consumer_id

        # Load deviation constraints
        for t in T:
            model.addConstr(
                x[i, t] >= ell[i, t] - member.reference_load[t],
                name=f"Deviation_positive_{i}_{t}"
            )

            model.addConstr(
                x[i, t] >= member.reference_load[t] - ell[i, t],
                name=f"Deviation_negative_{i}_{t}"
            )

        # Minimum daily energy requirement
        model.addConstr(
            gp.quicksum(ell[i, t] for t in T)
            >= member.min_daily_energy_kWh,
            name=f"Daily_energy_{i}"
        )

        # Battery constraints
        if member.has_battery:

            model.addConstr(
                soc[i, 0] == member.battery_initial_soc_kWh,
                name=f"Initial_SOC_{i}"
            )

            for t in T:
                model.addConstr(
                    soc[i, t + 1]
                    == soc[i, t]
                    + member.battery_charging_efficiency * p_ch[i, t]
                    - p_dis[i, t] / member.battery_discharging_efficiency,
                    name=f"Battery_balance_{i}_{t}"
                )

            # Cyclic end-of-day condition
            model.addConstr(
                soc[i, H] == member.battery_initial_soc_kWh,
                name=f"Final_SOC_{i}"
            )


# ------------------------------------------------
# 3. SOLVE REFERENCE MODEL R
# ------------------------------------------------

def solve_reference_model():

    model = gp.Model("Reference_Model_R")
    model.Params.OutputFlag = 0

    ell, pv, x, p_ch, p_dis, soc = create_member_variables(
        model, members, T
    )

    # Individual grid exchange variables
    p_imp = model.addVars(
        I, T, lb=0, name="Individual_Import"
    )

    p_exp = model.addVars(
        I, T, lb=0, name="Individual_Export"
    )

    # Individual power balance
    for member in members:
        i = member.consumer_id

        for t in T:
            charge = p_ch[i, t] if member.has_battery else 0
            discharge = p_dis[i, t] if member.has_battery else 0

            model.addConstr(
                pv[i, t] + p_imp[i, t] + discharge
                == ell[i, t] + charge + p_exp[i, t],
                name=f"Power_balance_{i}_{t}"
            )

    add_member_constraints(
        model, members, T, ell, pv, x, p_ch, p_dis, soc
    )

    # Reference objective
    objective = gp.quicksum(
        -member.linear_disutility * x[member.consumer_id, t]
        -member.pv_marginal_cost * pv[member.consumer_id, t]
        -price[t] * p_imp[member.consumer_id, t]
        -tau_imp * p_imp[member.consumer_id, t]
        +price[t] * p_exp[member.consumer_id, t]
        -tau_exp * p_exp[member.consumer_id, t]
        for member in members for t in T
    )

    model.setObjective(objective, GRB.MAXIMIZE)
    model.optimize()

    if model.Status != GRB.OPTIMAL:
        raise RuntimeError("Reference model R did not solve optimally.")

    result = {
        "model": model,
        "ell": ell,
        "pv": pv,
        "x": x,
        "p_ch": p_ch,
        "p_dis": p_dis,
        "soc": soc,
        "p_imp": p_imp,
        "p_exp": p_exp,
        "objective": model.ObjVal
    }

    return result


# ------------------------------------------------
# 4. SOLVE COMMUNITY CONTRACT MODEL C
# ------------------------------------------------

def solve_community_model():

    model = gp.Model("Community_Contract_Model_C")
    model.Params.OutputFlag = 0

    # Individual member variables
    ell, pv, x, p_ch, p_dis, soc = create_member_variables(
        model, members, T
    )

    # Community-level grid exchange variables
    P_imp = model.addVars(T, lb=0, name="Community_Import")
    P_exp = model.addVars(T, lb=0, name="Community_Export")

    # Community import splitting
    P_below = model.addVars(
        T, lb=0, name="Community_Import_Below_Cap"
    )

    P_above = model.addVars(
        T, lb=0, name="Community_Import_Above_Cap"
    )

    # Aggregated community power balance
    for t in T:

        total_net_demand = gp.quicksum(
            ell[member.consumer_id, t]
            + (p_ch[member.consumer_id, t]
               if member.has_battery else 0)
            - pv[member.consumer_id, t]
            - (p_dis[member.consumer_id, t]
               if member.has_battery else 0)
            for member in members
        )

        model.addConstr(
            P_imp[t] - P_exp[t] == total_net_demand,
            name=f"Community_Power_Balance_{t}"
        )

    # Community import splitting constraints
    for t in T:

        model.addConstr(
            P_imp[t] == P_below[t] + P_above[t],
            name=f"Import_Splitting_{t}"
        )

        model.addConstr(
            P_below[t] <= cap[t],
            name=f"Import_Below_Cap_{t}"
        )

    # Individual load, PV and battery constraints
    add_member_constraints(
        model, members, T, ell, pv, x, p_ch, p_dis, soc
    )

    # Community objective function
    member_operating_benefit = gp.quicksum(
        -member.linear_disutility * x[member.consumer_id, t]
        -member.pv_marginal_cost * pv[member.consumer_id, t]
        for member in members for t in T
    )

    energy_market_benefit = gp.quicksum(
        -price[t] * P_imp[t]
        +price[t] * P_exp[t]
        for t in T
    )

    discounted_grid_tariffs = gp.quicksum(
        -(1 - beta) * tau_imp * P_imp[t]
        -(1 - beta) * tau_exp * P_exp[t]
        for t in T
    )

    exceedance_penalty = gp.quicksum(
        -alpha * P_above[t] for t in T
    )

    objective = (
        member_operating_benefit
        + energy_market_benefit
        + discounted_grid_tariffs
        + exceedance_penalty
    )

    model.setObjective(objective, GRB.MAXIMIZE)
    model.optimize()

    if model.Status != GRB.OPTIMAL:
        raise RuntimeError("Community model C did not solve optimally.")

    result = {
        "model": model,
        "ell": ell,
        "pv": pv,
        "x": x,
        "p_ch": p_ch,
        "p_dis": p_dis,
        "soc": soc,
        "P_imp": P_imp,
        "P_exp": P_exp,
        "P_below": P_below,
        "P_above": P_above,
        "objective": model.ObjVal
    }

    return result


# ------------------------------------------------
# 5. RUN BOTH MODELS
# ------------------------------------------------

print("\nSolving Reference Model R...")
R = solve_reference_model()

print("Solving Community Contract Model C...")
C = solve_community_model()

print("\nBoth models solved successfully.")


# ------------------------------------------------
# 6. EXTRACT HOURLY RESULTS
# ------------------------------------------------

R_import = np.array([
    sum(R["p_imp"][member.consumer_id, t].X for member in members)
    for t in T
])

R_export = np.array([
    sum(R["p_exp"][member.consumer_id, t].X for member in members)
    for t in T
])

C_import = np.array([C["P_imp"][t].X for t in T])
C_export = np.array([C["P_exp"][t].X for t in T])
C_below = np.array([C["P_below"][t].X for t in T])
C_above = np.array([C["P_above"][t].X for t in T])

# ------------------------------------------------
# 7. CALCULATE COMMUNITY PERFORMANCE METRICS
# ------------------------------------------------

def calculate_metrics(imports, exports, cost, exceedance=None):

    if exceedance is None:
        exceedance = np.maximum(imports - cap, 0)

    return {
        "Total net cost (DKK)": cost,
        "Daily import (kWh)": imports.sum(),
        "Daily export (kWh)": exports.sum(),
        "Peak import (kW)": imports.max(),
        "Hours above feeder cap": int(
            np.sum(imports > cap + 1e-4)
        ),
        "Feeder exceedance (kWh)": exceedance.sum()
    }


R_metrics = calculate_metrics(
    R_import, R_export, -R["objective"]
)

C_metrics = calculate_metrics(
    C_import, C_export, -C["objective"], C_above
)

comparison_df = pd.DataFrame(
    {"Model R": R_metrics, "Model C": C_metrics}
).round(3)

print("\nCOMMUNITY PERFORMANCE COMPARISON")
display(comparison_df)

comparison_df.to_csv(
    TABLES_DIR / "R_vs_C_Comparison.csv"
)


# ------------------------------------------------
# 8. INDIVIDUAL MEMBER OPERATING COSTS
# ------------------------------------------------

# In Model C, individual grid bills cannot be directly
# obtained because the community has one shared meter.
# Therefore, this table reports only member operating costs.

member_rows = []

for member in members:

    i = member.consumer_id

    load_disutility = sum(
        member.linear_disutility * C["x"][i, t].X
        for t in T
    )

    pv_cost = sum(
        member.pv_marginal_cost * C["pv"][i, t].X
        for t in T
    )

    member_rows.append({
        "Consumer": i,
        "Load flexibility class": member.elasticity,
        "DER configuration": (
            "PV + Battery" if member.has_pv and member.has_battery
            else "PV only" if member.has_pv
            else "Battery only" if member.has_battery
            else "No DER"
        ),
        "Load disutility (DKK)": load_disutility,
        "PV generation cost (DKK)": pv_cost,
        "Individual operating cost (DKK)": (
            load_disutility + pv_cost
        )
    })

member_df = pd.DataFrame(member_rows)

print("\nINDIVIDUAL MEMBER OPERATING COSTS IN MODEL C")
display(member_df.round(3))

member_df.to_csv(
    TABLES_DIR / "C_Individual_Operating_Costs.csv",
    index=False
)


# ------------------------------------------------
# 9. DER CONFIGURATION SUMMARY TABLE
# ------------------------------------------------

der_summary = (
    member_df.groupby("DER configuration")
    .agg(
        Number_of_members=("Consumer", "count"),
        Total_load_disutility_DKK=("Load disutility (DKK)", "sum"),
        Total_PV_cost_DKK=("PV generation cost (DKK)", "sum"),
        Total_operating_cost_DKK=(
            "Individual operating cost (DKK)", "sum"
        )
    )
    .reset_index()
)

print("\nMODEL C: COMPARISON BY DER CONFIGURATION")
display(der_summary.round(3))

der_summary.to_csv(
    TABLES_DIR / "C_DER_Configuration_Summary.csv",
    index=False
)


# ------------------------------------------------
# 10. COMMUNITY GRID COST BREAKDOWN
# ------------------------------------------------

market_import_cost = np.sum(price * C_import)
market_export_revenue = np.sum(price * C_export)

discounted_import_tariff = np.sum(
    (1 - beta) * tau_imp * C_import
)

discounted_export_tariff = np.sum(
    (1 - beta) * tau_exp * C_export
)

total_penalty = alpha * C_above.sum()

total_load_disutility = member_df[
    "Load disutility (DKK)"
].sum()

total_pv_cost = member_df[
    "PV generation cost (DKK)"
].sum()

grid_cost = (
    market_import_cost
    - market_export_revenue
    + discounted_import_tariff
    + discounted_export_tariff
    + total_penalty
)

cost_breakdown = pd.DataFrame({
    "Cost component": [
        "Load disutility",
        "PV generation cost",
        "Day-ahead import cost",
        "Day-ahead export revenue",
        "Discounted import tariff",
        "Discounted export tariff",
        "Capacity exceedance penalty",
        "Total net cost"
    ],
    "Value (DKK)": [
        total_load_disutility,
        total_pv_cost,
        market_import_cost,
        -market_export_revenue,
        discounted_import_tariff,
        discounted_export_tariff,
        total_penalty,
        total_load_disutility + total_pv_cost + grid_cost
    ]
})

print("\nMODEL C: COMMUNITY COST BREAKDOWN")
display(cost_breakdown.round(3))

cost_breakdown.to_csv(
    TABLES_DIR / "C_Community_Cost_Breakdown.csv",
    index=False
)


# ------------------------------------------------
# 11. HOURLY COMMUNITY RESULTS TABLE
# ------------------------------------------------

hourly_df = pd.DataFrame({
    "Hour": np.array(T) + 1,
    "Day-ahead price (DKK/kWh)": price,
    "Community import R (kWh)": R_import,
    "Community import C (kWh)": C_import,
    "Community export C (kWh)": C_export,
    "Capacity limit (kW)": cap,
    "Import below cap (kWh)": C_below,
    "Import above cap (kWh)": C_above
})

print("\nHOURLY COMMUNITY RESULTS")
display(hourly_df.round(3))

hourly_df.to_csv(
    TABLES_DIR / "C_Hourly_Results.csv",
    index=False
)


# ------------------------------------------------
# 12. PLOT 1: HOURLY COMMUNITY IMPORT R VS C
# ------------------------------------------------

plt.figure(figsize=(11, 5))

plt.plot(
    np.array(T) + 1, R_import,
    marker="o", label="Model R"
)

plt.plot(
    np.array(T) + 1, C_import,
    marker="s", label="Model C"
)

plt.plot(
    np.array(T) + 1, cap,
    linestyle="--", label="Community capacity limit"
)

plt.xlabel("Hour")
plt.ylabel("Community import (kWh)")
plt.title("Hourly Community Import: Model R vs Model C")
plt.xticks(np.arange(1, H + 1))
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    PLOTS_DIR / "C1_Hourly_Import_R_vs_C.png",
    dpi=300
)
plt.show()


# ------------------------------------------------
# 13. PLOT 2: COMMUNITY CAPACITY EXCEEDANCE
# ------------------------------------------------

R_exceedance = np.maximum(R_import - cap, 0)

plt.figure(figsize=(11, 5))

plt.bar(
    np.array(T) + 1 - 0.2,
    R_exceedance,
    width=0.4,
    label="Model R"
)

plt.bar(
    np.array(T) + 1 + 0.2,
    C_above,
    width=0.4,
    label="Model C"
)

plt.xlabel("Hour")
plt.ylabel("Capacity exceedance (kWh)")
plt.title("Hourly Community Capacity Exceedance: R vs C")
plt.xticks(np.arange(1, H + 1))
plt.grid(axis="y", alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    PLOTS_DIR / "C2_Capacity_Exceedance_R_vs_C.png",
    dpi=300
)
plt.show()


# ------------------------------------------------
# 14. PLOT 3: MEMBER OPERATING COSTS
# ------------------------------------------------

plt.figure(figsize=(13, 5))

plt.bar(
    member_df["Consumer"],
    member_df["Individual operating cost (DKK)"]
)

plt.xlabel("Consumer")
plt.ylabel("Operating cost (DKK)")
plt.title(
    "Individual Operating Costs in Model C "
    "(Load Disutility + PV Cost)"
)
plt.xticks(rotation=45)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    PLOTS_DIR / "C3_Individual_Operating_Costs.png",
    dpi=300
)
plt.show()


# ------------------------------------------------
# 15. PLOT 4: OPERATING COST BY DER CONFIGURATION
# ------------------------------------------------

plt.figure(figsize=(9, 5))

plt.bar(
    der_summary["DER configuration"],
    der_summary["Total_operating_cost_DKK"]
)

plt.xlabel("DER configuration")
plt.ylabel("Total operating cost (DKK)")
plt.title("Model C: Operating Cost by DER Configuration")
plt.xticks(rotation=20)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    PLOTS_DIR / "C4_DER_Operating_Costs.png",
    dpi=300
)
plt.show()


# ------------------------------------------------
# 16. PLOT 5: COMMUNITY COST BREAKDOWN
# ------------------------------------------------

plot_costs = cost_breakdown[
    cost_breakdown["Cost component"] != "Total net cost"
]

plt.figure(figsize=(11, 5))

plt.bar(
    plot_costs["Cost component"],
    plot_costs["Value (DKK)"]
)

plt.axhline(0, linewidth=0.8)
plt.ylabel("Cost / revenue (DKK)")
plt.title("Model C: Community Cost Breakdown")
plt.xticks(rotation=35, ha="right")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    PLOTS_DIR / "C5_Community_Cost_Breakdown.png",
    dpi=300
)
plt.show()


# ------------------------------------------------
# 17. FINAL RESULTS
# ------------------------------------------------

print("\n================ MODEL C SUMMARY ================")

print(f"Community objective value: {C['objective']:.3f}")
print(f"Community net cost: {-C['objective']:.3f} DKK")
print(f"Total import: {C_import.sum():.3f} kWh")
print(f"Total export: {C_export.sum():.3f} kWh")
print(f"Peak import: {C_import.max():.3f} kW")
print(f"Total capacity exceedance: {C_above.sum():.3f} kWh")
print(f"Hours above capacity: {np.sum(C_import > cap + 1e-4)}")
print(f"Total penalty: {total_penalty:.3f} DKK")

print("\nResults saved in:")
print(RESULTS_DIR)

print("\nTables saved in:")
print(TABLES_DIR)

print("\nPlots saved in:")
print(PLOTS_DIR)

print("\nModel C implementation completed successfully.")


# Model validaton check 

# In[56]:


# ============================================================
# VALIDATION: Simultaneous community import and export in Model C
# ============================================================

tolerance = 1e-6

simultaneous_hours = []

for t in T:
    imp = C["P_imp"][t].X
    exp = C["P_exp"][t].X

    if imp > tolerance and exp > tolerance:
        simultaneous_hours.append({
            "Hour": t + 1,
            "Import (kW)": imp,
            "Export (kW)": exp
        })

if simultaneous_hours:
    print("WARNING: Simultaneous import and export detected!")
    print(f"Number of hours: {len(simultaneous_hours)}")

    for result in simultaneous_hours:
        print(
            f"Hour {result['Hour']}: "
            f"Import = {result['Import (kW)']:.6f} kW, "
            f"Export = {result['Export (kW)']:.6f} kW"
        )
else:
    print("VALIDATION PASSED: No simultaneous import and export detected.")


# ### Model R, I, and C comparison

# In[57]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
from pathlib import Path

# Output folders
RESULTS_DIR = ROOT / "results" / "Q1" / "Community_Contract_Model"
PLOTS_DIR = RESULTS_DIR / "Plots"
TABLES_DIR = RESULTS_DIR / "Tables"

PLOTS_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------
# 2. EXTRACT COMMUNITY IMPORT AND EXPORT
# ------------------------------------------------

# Model R and I: sum individual grid exchanges.
R_import = np.sum(
    [results_R[cid]["import"] for cid in I], axis=0
)
R_export = np.sum(
    [results_R[cid]["export"] for cid in I], axis=0
)

I_import = np.sum(
    [results_I[cid]["import"] for cid in I], axis=0
)
I_export = np.sum(
    [results_I[cid]["export"] for cid in I], axis=0
)

# Model C: one shared community meter.
C_import = np.array([C["P_imp"][t].X for t in T])
C_export = np.array([C["P_exp"][t].X for t in T])
C_above = np.array([C["P_above"][t].X for t in T])

# Physical exceedance of the common feeder cap.
R_exceedance = np.maximum(R_import - cap, 0)
I_exceedance = np.maximum(I_import - cap, 0)

# Model I: sum of individual contractual exceedances.
I_individual_exceedance = sum(
    results_I[cid]["individual_exceedance"] for cid in I
)

# Number of hours in which at least one Model I consumer
# exceeds their own individual contract cap.
I_hours_above_individual_cap = sum(
    np.any(
        results_I[cid]["import"]
        > results_I[cid]["individual_cap"] + 1e-4
    )
    for _ in [0]
)

# ------------------------------------------------
# 3. COMMUNITY PERFORMANCE SUMMARY
# ------------------------------------------------

R_total_cost = sum(results_R[cid]["net_cost"] for cid in I)
I_total_cost = sum(results_I[cid]["net_cost"] for cid in I)
C_total_cost = -C["objective"]

R_penalty = 0.0
I_penalty = sum(
    results_I[cid]["penalty_cost"] for cid in I
)
C_penalty = alpha * C_above.sum()

def model_summary(
    name, imports, exports, total_cost,
    exceedance, penalty, contractual_exceedance=np.nan,
    hours_above_individual=np.nan
):
    return {
        "Community objective value (DKK)": -total_cost,
        "Community net cost (DKK)": total_cost,
        "Total import (kWh)": imports.sum(),
        "Total export (kWh)": exports.sum(),
        "Peak import (kW)": imports.max(),
        "Feeder exceedance (kWh)": exceedance.sum(),
        "Hours above feeder cap": int(
            np.sum(imports > cap + 1e-4)
        ),
        "Individual contract exceedance (kWh)": contractual_exceedance,
        "Hours above individual cap": hours_above_individual,
        "Total penalty (DKK)": penalty
    }

# Count distinct clock hours where at least one member
# exceeds their individual Model I cap.
I_hours_above_individual_cap = int(sum(
    any(
        results_I[cid]["import"][t]
        > results_I[cid]["individual_cap"][t] + 1e-4
        for cid in I
    )
    for t in T
))

summary_R = model_summary(
    "R", R_import, R_export, R_total_cost,
    R_exceedance, R_penalty
)

summary_I = model_summary(
    "I", I_import, I_export, I_total_cost,
    I_exceedance, I_penalty,
    I_individual_exceedance,
    I_hours_above_individual_cap
)

summary_C = model_summary(
    "C", C_import, C_export, C_total_cost,
    C_above, C_penalty,
    C_above.sum(),
    np.sum(C_import > cap + 1e-4)
)

community_comparison = pd.DataFrame(
    [summary_R, summary_I, summary_C],
    index=["Model R", "Model I", "Model C"]
)

print("\n========== COMMUNITY PERFORMANCE: R, I AND C ==========")
display(community_comparison.round(3))

community_comparison.to_csv(
    TABLES_DIR / "Community_Performance_R_I_C.csv"
)

# ------------------------------------------------
# 4. COST COMPONENT COMPARISON
# ------------------------------------------------

# Models R and I: aggregate individual consumer cost components.
def aggregate_member_cost(results, key):
    return sum(results[cid][key] for cid in I)

R_costs = {
    "Load disutility": aggregate_member_cost(results_R, "deviation_cost"),
    "PV generation cost": aggregate_member_cost(results_R, "pv_cost"),
    "Day-ahead import cost": aggregate_member_cost(results_R, "energy_import_cost"),
    "Day-ahead export revenue": -aggregate_member_cost(results_R, "energy_export_revenue"),
    "Grid import tariff": aggregate_member_cost(results_R, "import_tariff_cost"),
    "Grid export tariff": aggregate_member_cost(results_R, "export_tariff_cost"),
    "Capacity exceedance penalty": 0.0
}

I_costs = {
    "Load disutility": aggregate_member_cost(results_I, "deviation_cost"),
    "PV generation cost": aggregate_member_cost(results_I, "pv_cost"),
    "Day-ahead import cost": aggregate_member_cost(results_I, "energy_import_cost"),
    "Day-ahead export revenue": -aggregate_member_cost(results_I, "energy_export_revenue"),
    "Grid import tariff": aggregate_member_cost(results_I, "import_tariff_cost"),
    "Grid export tariff": aggregate_member_cost(results_I, "export_tariff_cost"),
    "Capacity exceedance penalty": I_penalty
}

# Model C: costs are calculated at community level.
C_load_disutility = sum(
    member.linear_disutility
    * sum(C["x"][member.consumer_id, t].X for t in T)
    for member in members
)

C_pv_cost = sum(
    member.pv_marginal_cost
    * sum(C["pv"][member.consumer_id, t].X for t in T)
    for member in members
)

C_market_import_cost = np.sum(price * C_import)
C_market_export_revenue = np.sum(price * C_export)

C_import_tariff = np.sum(
    (1 - beta) * tau_imp * C_import
)
C_export_tariff = np.sum(
    (1 - beta) * tau_exp * C_export
)

C_costs = {
    "Load disutility": C_load_disutility,
    "PV generation cost": C_pv_cost,
    "Day-ahead import cost": C_market_import_cost,
    "Day-ahead export revenue": -C_market_export_revenue,
    "Grid import tariff": C_import_tariff,
    "Grid export tariff": C_export_tariff,
    "Capacity exceedance penalty": C_penalty
}

cost_comparison = pd.DataFrame({
    "Model R (DKK)": R_costs,
    "Model I (DKK)": I_costs,
    "Model C (DKK)": C_costs
})

cost_comparison.loc["Total net cost"] = [
    R_total_cost,
    I_total_cost,
    C_total_cost
]

print("\n========== COST COMPONENTS: R, I AND C ==========")
display(cost_comparison.round(3))

cost_comparison.to_csv(
    TABLES_DIR / "Cost_Component_Comparison_R_I_C.csv"
)

# Check that the cost components reconcile with each objective.
for model_name, component_sum, objective_cost in [
    ("R", sum(R_costs.values()), R_total_cost),
    ("I", sum(I_costs.values()), I_total_cost),
    ("C", sum(C_costs.values()), C_total_cost)
]:
    difference = abs(component_sum - objective_cost)
    print(f"{model_name} cost reconciliation difference: {difference:.8f} DKK")
    if difference > 1e-4:
        print(f"WARNING: Check the cost components for Model {model_name}.")

# ------------------------------------------------
# 5. MEMBER OPERATING COSTS IN ALL THREE MODELS
# ------------------------------------------------

# Important:
# Model C has one shared meter. Therefore, this table compares
# only member-level operating costs:
# load disutility + PV generation cost.
# It does NOT allocate the shared grid bill to individual members.

def der_label(member):
    if member.has_pv and member.has_battery:
        return "PV + Battery"
    elif member.has_pv:
        return "PV only"
    elif member.has_battery:
        return "Battery only"
    return "No DER"

member_rows = []

for member in members:
    cid = member.consumer_id

    R_operating = (
        results_R[cid]["deviation_cost"]
        + results_R[cid]["pv_cost"]
    )

    I_operating = (
        results_I[cid]["deviation_cost"]
        + results_I[cid]["pv_cost"]
    )

    C_load_cost = member.linear_disutility * sum(
        C["x"][cid, t].X for t in T
    )

    C_pv_member_cost = member.pv_marginal_cost * sum(
        C["pv"][cid, t].X for t in T
    )

    C_operating = C_load_cost + C_pv_member_cost

    member_rows.append({
        "Consumer": cid,
        "Flexibility class": member.elasticity,
        "DER configuration": der_label(member),
        "R operating cost (DKK)": R_operating,
        "I operating cost (DKK)": I_operating,
        "C operating cost (DKK)": C_operating
    })

member_comparison = pd.DataFrame(member_rows)

print("\n========== MEMBER OPERATING COSTS: R, I AND C ==========")
display(member_comparison.round(3))

member_comparison.to_csv(
    TABLES_DIR / "Member_Operating_Costs_R_I_C.csv",
    index=False
)

# ------------------------------------------------
# 6. OPERATING COST BY FLEXIBILITY CLASS AND DER
# ------------------------------------------------

category_comparison = (
    member_comparison
    .groupby(["Flexibility class", "DER configuration"], dropna=False)
    .agg(
        Number_of_members=("Consumer", "count"),
        R_average_operating_cost=("R operating cost (DKK)", "mean"),
        I_average_operating_cost=("I operating cost (DKK)", "mean"),
        C_average_operating_cost=("C operating cost (DKK)", "mean")
    )
    .reset_index()
)

print("\n========== OPERATING COST BY CONSUMER CATEGORY ==========")
display(category_comparison.round(3))

category_comparison.to_csv(
    TABLES_DIR / "Operating_Cost_By_Category_R_I_C.csv",
    index=False
)

# ------------------------------------------------
# 7. HOURLY COMMUNITY RESULTS
# ------------------------------------------------

hourly_comparison = pd.DataFrame({
    "Hour": np.array(T) + 1,
    "Capacity limit (kW)": cap,

    "R import (kWh)": R_import,
    "I import (kWh)": I_import,
    "C import (kWh)": C_import,

    "R export (kWh)": R_export,
    "I export (kWh)": I_export,
    "C export (kWh)": C_export,

    "R feeder exceedance (kWh)": R_exceedance,
    "I feeder exceedance (kWh)": I_exceedance,
    "C community exceedance (kWh)": C_above
})

print("\n========== HOURLY RESULTS: R, I AND C ==========")
display(hourly_comparison.round(3))

hourly_comparison.to_csv(
    TABLES_DIR / "Hourly_Results_R_I_C.csv",
    index=False
)

# ------------------------------------------------
# 8. PLOT 1: HOURLY COMMUNITY IMPORT
# ------------------------------------------------

hours = np.array(T) + 1

plt.figure(figsize=(12, 5))
plt.plot(hours, R_import, marker="o", label="Model R")
plt.plot(hours, I_import, marker="s", label="Model I")
plt.plot(hours, C_import, marker="^", label="Model C")
plt.plot(hours, cap, linestyle="--", label="Community capacity limit")

plt.xlabel("Hour")
plt.ylabel("Community import (kWh per hour)")
plt.title("Hourly Community Import: Models R, I and C")
plt.xticks(hours)
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(PLOTS_DIR / "01_Hourly_Import_R_I_C.png", dpi=300)
plt.show()

# ------------------------------------------------
# 9. PLOT 2: COMMUNITY FEEDER EXCEEDANCE
# ------------------------------------------------

width = 0.25

plt.figure(figsize=(12, 5))
plt.bar(hours - width, R_exceedance, width=width, label="Model R")
plt.bar(hours, I_exceedance, width=width, label="Model I")
plt.bar(hours + width, C_above, width=width, label="Model C")

plt.xlabel("Hour")
plt.ylabel("Community feeder exceedance (kWh)")
plt.title("Hourly Community Feeder Exceedance: R, I and C")
plt.xticks(hours)
plt.grid(axis="y", alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(PLOTS_DIR / "02_Feeder_Exceedance_R_I_C.png", dpi=300)
plt.show()

# ------------------------------------------------
# 10. PLOT 3: COST COMPONENT COMPARISON
# ------------------------------------------------

cost_plot = cost_comparison.drop(index="Total net cost")

ax = cost_plot.plot(
    kind="bar",
    figsize=(13, 6)
)

ax.set_xlabel("Cost component")
ax.set_ylabel("Cost / revenue (DKK)")
ax.set_title("Community Cost Components: Models R, I and C")
ax.axhline(0, linewidth=0.8)
plt.xticks(rotation=35, ha="right")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(PLOTS_DIR / "03_Cost_Components_R_I_C.png", dpi=300)
plt.show()

# ------------------------------------------------
# 11. PLOT 4: MEMBER OPERATING COSTS
# ------------------------------------------------

member_plot = member_comparison.set_index("Consumer")[
    [
        "R operating cost (DKK)",
        "I operating cost (DKK)",
        "C operating cost (DKK)"
    ]
]

ax = member_plot.plot(
    kind="bar",
    figsize=(14, 6)
)

ax.set_xlabel("Consumer")
ax.set_ylabel("Operating cost (DKK)")
ax.set_title(
    "Member Operating Costs in R, I and C "
    "(Load Disutility + PV Generation Cost)"
)
plt.xticks(rotation=45)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(PLOTS_DIR / "04_Member_Operating_Costs_R_I_C.png", dpi=300)
plt.show()

# ------------------------------------------------
# 12. PLOT 5: AVERAGE OPERATING COST BY DER CONFIGURATION
# ------------------------------------------------

der_comparison = (
    member_comparison
    .groupby("DER configuration")[
        [
            "R operating cost (DKK)",
            "I operating cost (DKK)",
            "C operating cost (DKK)"
        ]
    ]
    .mean()
)

ax = der_comparison.plot(
    kind="bar",
    figsize=(11, 5)
)

ax.set_xlabel("DER configuration")
ax.set_ylabel("Average operating cost per member (DKK)")
ax.set_title("Average Member Operating Cost by DER Configuration")
plt.xticks(rotation=20, ha="right")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(PLOTS_DIR / "05_Operating_Cost_By_DER_R_I_C.png", dpi=300)
plt.show()

# ------------------------------------------------
# 13. FINAL SUMMARY
# ------------------------------------------------

print("\n========== FINAL THREE-MODEL SUMMARY ==========")

for model_name, total_cost, imports, exports, penalty in [
    ("R", R_total_cost, R_import, R_export, R_penalty),
    ("I", I_total_cost, I_import, I_export, I_penalty),
    ("C", C_total_cost, C_import, C_export, C_penalty)
]:
    print(f"\nModel {model_name}")
    print(f"Objective value: {-total_cost:.3f} DKK")
    print(f"Net cost: {total_cost:.3f} DKK")
    print(f"Total import: {imports.sum():.3f} kWh")
    print(f"Total export: {exports.sum():.3f} kWh")
    print(f"Peak import: {imports.max():.3f} kW")
    print(f"Penalty: {penalty:.3f} DKK")

print("\nAll comparison tables and plots saved in:")
print(RESULTS_DIR)


# ### Sensitivity analysis

# In[58]:


# ================================================================
# QUESTION 1 - SENSITIVITY ANALYSIS
# Models R, I and C
# One-parameter-at-a-time analysis
# ================================================================

# ------------------------------------------------
# 1. BASE CONTRACT PARAMETERS
# ------------------------------------------------

base_cap = np.asarray(
    com.contract.capacity_limit_kW, dtype=float
).copy()

base_beta = com.contract.tariff_discount_ratio
base_alpha = com.contract.penalty_DKK_per_kWh

base_individual_caps = {
    cid: np.asarray(
        com.contract.individual_capacity_limit_kW[cid],
        dtype=float
    ).copy()
    for cid in I
}

# Sensitivity values
CAPACITY_FACTORS = [0.70, 0.85, 1.00, 1.15, 1.30]
DISCOUNT_VALUES = [0.00, 0.25, 0.50, 0.75, 0.90]
PENALTY_VALUES = [0, 5, 10, 20, 40]

# Output folders
RESULTS_DIR = ROOT / "results" / "Q1" / "Sensitivity_Analysis"
PLOTS_DIR = RESULTS_DIR / "Plots"
TABLES_DIR = RESULTS_DIR / "Tables"

PLOTS_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------
# 2. REFERENCE MODEL R
# R does not change when contract parameters change.
# ------------------------------------------------

R_import_sens = np.sum(
    [results_R[cid]["import"] for cid in I],
    axis=0
)

R_export_sens = np.sum(
    [results_R[cid]["export"] for cid in I],
    axis=0
)

R_cost_sens = sum(
    results_R[cid]["net_cost"] for cid in I
)


# ------------------------------------------------
# 3. FUNCTION TO RUN MODEL I
# ------------------------------------------------

def run_model_I_sensitivity(capacity_factor, beta_s, alpha_s):

    scenario_results = {}

    for member in members:

        cid = member.consumer_id

        scaled_individual_cap = (
            base_individual_caps[cid] * capacity_factor
        )

        scenario_results[cid] = solve_one_consumer(
            data=member,
            model_type="I",
            individual_cap=scaled_individual_cap,
            beta=beta_s,
            alpha=alpha_s
        )

    aggregate_import = np.sum(
        [scenario_results[cid]["import"] for cid in I],
        axis=0
    )

    aggregate_export = np.sum(
        [scenario_results[cid]["export"] for cid in I],
        axis=0
    )

    total_cost = sum(
        scenario_results[cid]["net_cost"] for cid in I
    )

    total_penalty = sum(
        scenario_results[cid]["penalty_cost"] for cid in I
    )

    individual_exceedance = sum(
        scenario_results[cid]["individual_exceedance"]
        for cid in I
    )

    # Count hours in which at least one consumer exceeds
    # their individual capacity limit.
    hours_above_individual_cap = int(np.sum(
        np.any(
            np.vstack([
                scenario_results[cid]["import"]
                > scenario_results[cid]["individual_cap"] + 1e-4
                for cid in I
            ]),
            axis=0
        )
    ))

    return {
        "net_cost": total_cost,
        "import": aggregate_import,
        "export": aggregate_export,
        "penalty": total_penalty,
        "individual_exceedance": individual_exceedance,
        "hours_above_individual_cap": hours_above_individual_cap
    }


# ------------------------------------------------
# 4. FUNCTION TO RUN MODEL C
# ------------------------------------------------

def run_model_C_sensitivity(capacity_factor, beta_s, alpha_s):

    # Model C reads these parameters as global variables.
    global beta, alpha, cap

    beta = beta_s
    alpha = alpha_s
    cap = base_cap * capacity_factor

    C_scenario = solve_community_model()

    aggregate_import = np.array([
        C_scenario["P_imp"][t].X for t in T
    ])

    aggregate_export = np.array([
        C_scenario["P_exp"][t].X for t in T
    ])

    aggregate_above = np.array([
        C_scenario["P_above"][t].X for t in T
    ])

    total_cost = -C_scenario["objective"]

    total_penalty = alpha_s * aggregate_above.sum()

    result = {
        "net_cost": total_cost,
        "import": aggregate_import,
        "export": aggregate_export,
        "penalty": total_penalty,
        "feeder_exceedance": aggregate_above.sum()
    }

    # Dispose of the Gurobi model after extracting results.
    C_scenario["model"].dispose()

    return result


# ------------------------------------------------
# 5. CALCULATE COMPARISON METRICS
# ------------------------------------------------

def create_sensitivity_row(
    scenario_name,
    parameter,
    parameter_value,
    model_name,
    result,
    scenario_cap
):

    imports = result["import"]
    exports = result["export"]

    physical_exceedance = np.maximum(
        imports - scenario_cap, 0
    )

    row = {
        "Sensitivity": scenario_name,
        "Parameter": parameter,
        "Parameter value": parameter_value,
        "Model": model_name,
        "Net cost (DKK)": result["net_cost"],
        "Benefit vs R (DKK)": (
            R_cost_sens - result["net_cost"]
        ),
        "Daily import (kWh)": imports.sum(),
        "Daily export (kWh)": exports.sum(),
        "Peak import (kW)": imports.max(),
        "Feeder exceedance (kWh)": (
            physical_exceedance.sum()
        ),
        "Hours above feeder cap": int(
            np.sum(imports > scenario_cap + 1e-4)
        ),
        "Maximum hourly exceedance (kW)": (
            physical_exceedance.max()
        ),
        "Penalty (DKK)": result["penalty"]
    }

    if model_name == "Model I":
        row["Individual contract exceedance (kWh)"] = (
            result["individual_exceedance"]
        )
        row["Hours above individual cap"] = (
            result["hours_above_individual_cap"]
        )
    else:
        row["Individual contract exceedance (kWh)"] = np.nan
        row["Hours above individual cap"] = np.nan

    return row


# ------------------------------------------------
# 6. RUN ALL SENSITIVITY SCENARIOS
# ------------------------------------------------

sensitivity_rows = []


def run_scenario(
    scenario_name,
    parameter,
    parameter_value,
    capacity_factor,
    beta_s,
    alpha_s
):

    scenario_cap = base_cap * capacity_factor

    # Model R: unchanged dispatch and cost.
    # Its exceedance is recalculated using the scenario cap.
    R_result = {
        "net_cost": R_cost_sens,
        "import": R_import_sens,
        "export": R_export_sens,
        "penalty": 0.0
    }

    sensitivity_rows.append(
        create_sensitivity_row(
            scenario_name,
            parameter,
            parameter_value,
            "Model R",
            R_result,
            scenario_cap
        )
    )

    # Model I
    I_result = run_model_I_sensitivity(
        capacity_factor,
        beta_s,
        alpha_s
    )

    sensitivity_rows.append(
        create_sensitivity_row(
            scenario_name,
            parameter,
            parameter_value,
            "Model I",
            I_result,
            scenario_cap
        )
    )

    # Model C
    C_result = run_model_C_sensitivity(
        capacity_factor,
        beta_s,
        alpha_s
    )

    sensitivity_rows.append(
        create_sensitivity_row(
            scenario_name,
            parameter,
            parameter_value,
            "Model C",
            C_result,
            scenario_cap
        )
    )

    print(
        f"Completed {scenario_name}: "
        f"{parameter} = {parameter_value}"
    )


# ------------------------------------------------
# 7. CAPACITY LIMIT SENSITIVITY
# ------------------------------------------------

print("\nRunning capacity-limit sensitivity...")

for factor in CAPACITY_FACTORS:

    run_scenario(
        scenario_name="Capacity limit",
        parameter="Capacity factor",
        parameter_value=factor,
        capacity_factor=factor,
        beta_s=base_beta,
        alpha_s=base_alpha
    )


# ------------------------------------------------
# 8. TARIFF DISCOUNT SENSITIVITY
# ------------------------------------------------

print("\nRunning tariff-discount sensitivity...")

for beta_value in DISCOUNT_VALUES:

    run_scenario(
        scenario_name="Tariff discount",
        parameter="Tariff discount ratio",
        parameter_value=beta_value,
        capacity_factor=1.0,
        beta_s=beta_value,
        alpha_s=base_alpha
    )


# ------------------------------------------------
# 9. PENALTY SENSITIVITY
# ------------------------------------------------

print("\nRunning penalty sensitivity...")

for alpha_value in PENALTY_VALUES:

    run_scenario(
        scenario_name="Penalty",
        parameter="Penalty rate (DKK/kWh)",
        parameter_value=alpha_value,
        capacity_factor=1.0,
        beta_s=base_beta,
        alpha_s=alpha_value
    )


# ------------------------------------------------
# 10. CREATE AND SAVE RESULTS TABLE
# ------------------------------------------------

sensitivity_df = pd.DataFrame(sensitivity_rows)

sensitivity_df = sensitivity_df.sort_values(
    ["Sensitivity", "Parameter value", "Model"]
).reset_index(drop=True)

print("\n================ SENSITIVITY RESULTS ================")
display(sensitivity_df.round(3))

sensitivity_df.to_csv(
    TABLES_DIR / "Q1_sensitivity_results.csv",
    index=False
)


# ------------------------------------------------
# 11. PLOT SENSITIVITY RESULTS
# ------------------------------------------------

plot_metrics = [
    ("Net cost (DKK)", "Community net cost"),
    ("Peak import (kW)", "Peak community import"),
    ("Feeder exceedance (kWh)", "Feeder capacity exceedance"),
    ("Penalty (DKK)", "Capacity exceedance penalty")
]

for scenario_name in [
    "Capacity limit",
    "Tariff discount",
    "Penalty"
]:

    subset = sensitivity_df[
        sensitivity_df["Sensitivity"] == scenario_name
    ]

    parameter_values = sorted(
        subset["Parameter value"].unique()
    )

    for metric, ylabel in plot_metrics:

        plt.figure(figsize=(8, 5))

        for model_name in ["Model R", "Model I", "Model C"]:

            model_data = subset[
                subset["Model"] == model_name
            ].sort_values("Parameter value")

            plt.plot(
                model_data["Parameter value"],
                model_data[metric],
                marker="o",
                label=model_name
            )

        plt.xlabel(
            "Capacity factor"
            if scenario_name == "Capacity limit"
            else "Tariff discount ratio"
            if scenario_name == "Tariff discount"
            else "Penalty rate (DKK/kWh)"
        )

        plt.ylabel(ylabel)
        plt.title(f"{ylabel}: {scenario_name} sensitivity")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()

        filename = (
            scenario_name.lower().replace(" ", "_")
            + "_"
            + metric.lower().replace(" ", "_").replace("(", "").replace(")", "")
            + ".png"
        )

        plt.savefig(
            PLOTS_DIR / filename,
            dpi=300,
            bbox_inches="tight"
        )

        plt.show()


# ------------------------------------------------
# 12. RESTORE BASE CONTRACT PARAMETERS
# ------------------------------------------------

beta = base_beta
alpha = base_alpha
cap = base_cap.copy()

print("\nSensitivity analysis completed.")


# ### Settlement Analysis

# In[59]:


# ================================================================
# PREPARE MODEL C RESULTS FOR SETTLEMENT
# This cell does NOT calculate individual settlements.
# It extracts and stores the values needed for the next cell.
# ================================================================

# Output folders
RESULTS_DIR = ROOT / "results" / "Q1" / "Settlement_Analysis"
PLOTS_DIR = RESULTS_DIR / "Plots"
TABLES_DIR = RESULTS_DIR / "Tables"

PLOTS_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)

# 1. Extract dual values from community power balance constraints

balance_constraints = {
    t: C["model"].getConstrByName(
        f"Community_Power_Balance_{t}"
    )
    for t in T
}

# Check that all constraints were found
if any(constr is None for constr in balance_constraints.values()):
    raise RuntimeError(
        "Could not find all community power balance constraints."
    )

# Store raw Gurobi dual values
community_duals = {
    t: balance_constraints[t].Pi
    for t in T
}

# 2. Calculate each member's hourly net exchange in Model C
# Positive = net demand from the community grid
# Negative = net injection into the community

member_net_exchange_C = {}

for member in members:
    i = member.consumer_id

    for t in T:
        charge = (
            C["p_ch"][i, t].X
            if member.has_battery else 0.0
        )

        discharge = (
            C["p_dis"][i, t].X
            if member.has_battery else 0.0
        )

        member_net_exchange_C[i, t] = (
            C["ell"][i, t].X
            + charge
            - C["pv"][i, t].X
            - discharge
        )

# 3. Create a table of hourly dual values

dual_df = pd.DataFrame({
    "Hour": np.array(T) + 1,
    "Community balance dual (DKK/kWh)": [
        community_duals[t] for t in T
    ]
})

print("\nMODEL C: HOURLY POWER BALANCE DUAL VALUES")
display(dual_df.round(4))

# 4. Check community power balance

balance_check = pd.DataFrame({
    "Hour": np.array(T) + 1,
    "Sum of member net exchanges (kW)": [
        sum(member_net_exchange_C[i, t] for i in I)
        for t in T
    ],
    "Community net import (kW)": [
        C["P_imp"][t].X - C["P_exp"][t].X
        for t in T
    ]
})

balance_check["Difference (kW)"] = (
    balance_check["Sum of member net exchanges (kW)"]
    - balance_check["Community net import (kW)"]
)

print("\nMODEL C: POWER BALANCE VERIFICATION")
display(balance_check.round(6))

# 5. Save preparation data for the settlement cell

dual_df.to_csv(
    TABLES_DIR / "C_Hourly_Balance_Duals.csv",
    index=False
)

net_exchange_df = pd.DataFrame([
    {
        "Consumer": i,
        "Hour": t + 1,
        "Net exchange (kW)": member_net_exchange_C[i, t]
    }
    for i in I for t in T
])

net_exchange_df.to_csv(
    TABLES_DIR / "C_Member_Net_Exchange.csv",
    index=False
)

print("\nSettlement preparation completed.")
print("Dual values and member net exchanges are stored.")


# ### Settlement

# In[60]:


# =====================================================================
# QUESTION 1 - SETTLEMENT AND INDIVIDUAL COST COMPARISON
#
# Models: R (Reference), I (Individual contract), C (Community contract)
#
# Outputs:
# 1. Individual total cost comparison table
# 2. Individual electricity payment comparison table
# 3. Summary by equipment category
# 4. Summary by flexibility class
# 5. Individual rationality checks
# 6. Budget balance check
# 7. Four comparison plots
#
# This cell does NOT solve or modify any optimisation model.
# =====================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
# ================================================================
# 1. FOLDER PATHS
# ================================================================

TABLES_DIR = (
    PROJECT_DIR / "results" / "Q1" /
    "Settlement_Analysis" / "Tables"
)

PLOTS_DIR = (
    PROJECT_DIR / "results" / "Q1" /
    "Settlement_Analysis" / "Plots"
)

# These only ensure the existing folders are available.
# They do not delete or replace existing contents.
TABLES_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------
# 1. CHECK REQUIRED VARIABLES
# ---------------------------------------------------------------------

required_objects = [
    "R", "C", "results_I", "members", "T", "I",
    "price", "tau_imp", "tau_exp",
    "community_duals", "member_net_exchange_C",
    "TABLES_DIR", "PLOTS_DIR"
]

missing = [name for name in required_objects if name not in globals()]

if missing:
    raise NameError(
        "Missing variables: " + ", ".join(missing)
        + ". Run the relevant model and preparation cells first."
    )

# ---------------------------------------------------------------------
# 2. HELPER FUNCTIONS
# ---------------------------------------------------------------------

def get_member_result(results, consumer_id):
    """Retrieve a consumer result using its ID."""
    if consumer_id in results:
        return results[consumer_id]
    if str(consumer_id) in results:
        return results[str(consumer_id)]
    raise KeyError(f"Consumer {consumer_id} not found in results.")


def get_result_array(result, possible_keys, consumer_id, model_name):
    """Retrieve an hourly array from a result dictionary."""
    for key in possible_keys:
        if key in result:
            return np.asarray(result[key], dtype=float)

    raise KeyError(
        f"Could not find any of {possible_keys} for {consumer_id} "
        f"in Model {model_name}. Available keys: {list(result.keys())}"
    )


def get_model_I_total_cost(result, consumer_id):
    """Retrieve the total net cost from Model I."""
    if "net_cost" in result:
        return float(result["net_cost"])

    if "objective" in result:
        return -float(result["objective"])

    raise KeyError(
        f"Model I result for {consumer_id} has no 'net_cost' "
        f"or 'objective'. Available keys: {list(result.keys())}"
    )


def get_flexibility_label(member):
    """Identify the flexibility class from the member data."""
    for attribute in ["elasticity", "flexibility_class",
                      "slope_class", "load_flexibility"]:
        if hasattr(member, attribute):
            value = getattr(member, attribute)
            if value is not None:
                return str(value)

    # Fallback: identify the class using the linear disutility coefficient.
    coefficient = float(member.linear_disutility)
    return f"cL={coefficient:g}"


def get_der_category(member):
    """Classify a member according to installed equipment."""
    has_pv = bool(member.has_pv)
    has_battery = bool(member.has_battery)

    if has_pv and has_battery:
        return "PV + Battery"
    elif has_pv:
        return "PV only"
    elif has_battery:
        return "Battery only"
    else:
        return "No DER"


# ---------------------------------------------------------------------
# 3. INTERNAL HOURLY SETTLEMENT PRICES
# ---------------------------------------------------------------------
#
# Model C balance:
# P_imp - P_exp = total member net demand
#
# With the maximisation objective and this constraint orientation,
# the internal marginal price is taken as -Pi.
#
# The sign convention should be checked against the finite-difference
# test discussed after the code.
# ---------------------------------------------------------------------

internal_prices = {
    t: -float(community_duals[t])
    for t in T
}

internal_price_df = pd.DataFrame({
    "Hour": [t + 1 for t in T],
    "Raw balance dual (DKK/kWh)": [
        float(community_duals[t]) for t in T
    ],
    "Internal price (DKK/kWh)": [
        internal_prices[t] for t in T
    ]
})

print("\nMODEL C - INTERNAL HOURLY PRICES")
display(internal_price_df.round(4))

internal_price_df.to_csv(
    TABLES_DIR / "Settlement_Internal_Hourly_Prices.csv",
    index=False
)


# ---------------------------------------------------------------------
# 4. CALCULATE INDIVIDUAL COSTS AND PAYMENTS
# ---------------------------------------------------------------------

individual_rows = []

for member in members:

    i = member.consumer_id

    # ==============================================================
    # MODEL R - REFERENCE
    # ==============================================================

    # Equipment operating cost
    R_load_cost = sum(
        member.linear_disutility * R["x"][i, t].X
        for t in T
    )

    R_pv_cost = sum(
        member.pv_marginal_cost * R["pv"][i, t].X
        for t in T
    )

    R_operating_cost = R_load_cost + R_pv_cost

    # Electricity payment: imports minus export revenue
    R_import_payment = sum(
        (price[t] + tau_imp) * R["p_imp"][i, t].X
        for t in T
    )

    R_export_revenue = sum(
        (price[t] - tau_exp) * R["p_exp"][i, t].X
        for t in T
    )

    R_electricity_payment = (
        R_import_payment - R_export_revenue
    )

    R_total_cost = (
        R_operating_cost + R_electricity_payment
    )

    # ==============================================================
    # MODEL I - INDIVIDUAL CONTRACT
    # ==============================================================

    result_I = get_member_result(results_I, i)

    # Total net cost as returned by the Model I optimisation
    I_total_cost = get_model_I_total_cost(result_I, i)

    # Hourly import and export
    I_import = get_result_array(
        result_I, ["import", "p_imp"], i, "I"
    )

    I_export = get_result_array(
        result_I, ["export", "p_exp"], i, "I"
    )

    # Below-cap and above-cap import
    I_import_below = get_result_array(
        result_I,
        ["import_below", "p_imp_below"],
        i, "I"
    )

    I_import_above = get_result_array(
        result_I,
        ["import_above", "p_imp_above"],
        i, "I"
    )

    # Electricity payment under the individual contract:
    # Day-ahead energy price applies to all imports/exports.
    # Discount applies to grid tariffs below the individual cap.
    # Full tariff and penalty apply to imports above the cap.

    I_import_energy_cost = sum(
        price[t] * I_import[t] for t in T
    )

    I_import_tariff_below = sum(
        (1 - beta) * tau_imp * I_import_below[t]
        for t in T
    )

    I_import_tariff_above = sum(
        tau_imp * I_import_above[t]
        for t in T
    )

    I_penalty = sum(
        alpha * I_import_above[t]
        for t in T
    )

    I_export_energy_revenue = sum(
        price[t] * I_export[t] for t in T
    )

    I_export_tariff = sum(
        (1 - beta) * tau_exp * I_export[t]
        for t in T
    )

    I_electricity_payment = (
        I_import_energy_cost
        + I_import_tariff_below
        + I_import_tariff_above
        + I_penalty
        - I_export_energy_revenue
        + I_export_tariff
    )

    # Derive operating cost from total cost minus electricity payment.
    # This avoids reconstructing Model I's operating cost using
    # potentially different variable names.
    I_operating_cost = (
        I_total_cost - I_electricity_payment
    )

    # ==============================================================
    # MODEL C - COMMUNITY CONTRACT
    # ==============================================================

    C_load_cost = sum(
        member.linear_disutility * C["x"][i, t].X
        for t in T
    )

    C_pv_cost = sum(
        member.pv_marginal_cost * C["pv"][i, t].X
        for t in T
    )

    C_operating_cost = C_load_cost + C_pv_cost

    # Member's internal settlement payment
    C_settlement_payment = sum(
        internal_prices[t] * member_net_exchange_C[i, t]
        for t in T
    )

    C_total_cost = (
        C_operating_cost + C_settlement_payment
    )

    # ==============================================================
    # COMPARISON AND CLASSIFICATION
    # ==============================================================

    der_category = get_der_category(member)
    flexibility_class = get_flexibility_label(member)

    individual_rows.append({

        "Consumer": i,
        "Flexibility class": flexibility_class,
        "Equipment category": der_category,

        # Operating costs
        "Operating cost R (DKK)": R_operating_cost,
        "Operating cost I (DKK)": I_operating_cost,
        "Operating cost C (DKK)": C_operating_cost,

        # Electricity payments
        "Electricity payment R (DKK)": R_electricity_payment,
        "Electricity payment I (DKK)": I_electricity_payment,
        "Settlement payment C (DKK)": C_settlement_payment,

        # Total individual costs
        "Total cost R (DKK)": R_total_cost,
        "Total cost I (DKK)": I_total_cost,
        "Total cost C (DKK)": C_total_cost,

        # Benefits: positive means C is cheaper
        "Benefit C vs R (DKK)": R_total_cost - C_total_cost,
        "Benefit C vs I (DKK)": I_total_cost - C_total_cost,

        # Individual rationality
        "IR vs R": C_total_cost <= R_total_cost + 1e-5,
        "IR vs I": C_total_cost <= I_total_cost + 1e-5
    })


individual_df = pd.DataFrame(individual_rows)

# ---------------------------------------------------------------------
# 5. INDIVIDUAL TOTAL COST COMPARISON
# ---------------------------------------------------------------------

total_cost_columns = [
    "Consumer",
    "Equipment category",
    "Flexibility class",
    "Operating cost R (DKK)",
    "Operating cost I (DKK)",
    "Operating cost C (DKK)",
    "Total cost R (DKK)",
    "Total cost I (DKK)",
    "Total cost C (DKK)",
    "Benefit C vs R (DKK)",
    "Benefit C vs I (DKK)"
]

print("\n====================================================")
print("TABLE 1 - INDIVIDUAL TOTAL COST COMPARISON")
print("====================================================")

display(
    individual_df[total_cost_columns].round(3)
)

individual_df[total_cost_columns].to_csv(
    TABLES_DIR / "Individual_Total_Cost_Comparison.csv",
    index=False
)


# ---------------------------------------------------------------------
# 6. INDIVIDUAL ELECTRICITY PAYMENT COMPARISON
# ---------------------------------------------------------------------

payment_columns = [
    "Consumer",
    "Equipment category",
    "Flexibility class",
    "Electricity payment R (DKK)",
    "Electricity payment I (DKK)",
    "Settlement payment C (DKK)"
]

print("\n====================================================")
print("TABLE 2 - INDIVIDUAL ELECTRICITY PAYMENT COMPARISON")
print("====================================================")

display(
    individual_df[payment_columns].round(3)
)

individual_df[payment_columns].to_csv(
    TABLES_DIR / "Individual_Electricity_Payment_Comparison.csv",
    index=False
)


# ---------------------------------------------------------------------
# 7. INDIVIDUAL RATIONALITY
# ---------------------------------------------------------------------

number_members = len(individual_df)

IR_R_count = int(individual_df["IR vs R"].sum())
IR_I_count = int(individual_df["IR vs I"].sum())

print("\n====================================================")
print("INDIVIDUAL RATIONALITY RESULTS")
print("====================================================")

print(f"Members individually rational vs R: {IR_R_count}/{number_members}")
print(f"Members individually rational vs I: {IR_I_count}/{number_members}")

print("\nMembers worse off under C compared with R:")
display(
    individual_df.loc[
        ~individual_df["IR vs R"],
        [
            "Consumer",
            "Equipment category",
            "Flexibility class",
            "Total cost R (DKK)",
            "Total cost C (DKK)"
        ]
    ].round(3)
)

print("\nMembers worse off under C compared with I:")
display(
    individual_df.loc[
        ~individual_df["IR vs I"],
        [
            "Consumer",
            "Equipment category",
            "Flexibility class",
            "Total cost I (DKK)",
            "Total cost C (DKK)"
        ]
    ].round(3)
)


# ---------------------------------------------------------------------
# 8. SUMMARY BY EQUIPMENT CATEGORY
# ---------------------------------------------------------------------

equipment_order = [
    "No DER",
    "PV only",
    "Battery only",
    "PV + Battery"
]

equipment_summary = (
    individual_df
    .groupby("Equipment category")
    .agg(
        Number_of_members=("Consumer", "count"),

        Average_total_cost_R=("Total cost R (DKK)", "mean"),
        Average_total_cost_I=("Total cost I (DKK)", "mean"),
        Average_total_cost_C=("Total cost C (DKK)", "mean"),

        Average_payment_R=("Electricity payment R (DKK)", "mean"),
        Average_payment_I=("Electricity payment I (DKK)", "mean"),
        Average_payment_C=("Settlement payment C (DKK)", "mean"),

        Average_benefit_vs_R=("Benefit C vs R (DKK)", "mean"),
        Average_benefit_vs_I=("Benefit C vs I (DKK)", "mean"),

        IR_members_vs_R=("IR vs R", "sum"),
        IR_members_vs_I=("IR vs I", "sum")
    )
    .reindex(equipment_order)
    .reset_index()
)

print("\n====================================================")
print("TABLE 3 - SUMMARY BY EQUIPMENT CATEGORY")
print("====================================================")

display(equipment_summary.round(3))

equipment_summary.to_csv(
    TABLES_DIR / "Settlement_Summary_by_Equipment.csv",
    index=False
)


# ---------------------------------------------------------------------
# 9. SUMMARY BY FLEXIBILITY CLASS
# ---------------------------------------------------------------------

flexibility_summary = (
    individual_df
    .groupby("Flexibility class")
    .agg(
        Number_of_members=("Consumer", "count"),

        Average_total_cost_R=("Total cost R (DKK)", "mean"),
        Average_total_cost_I=("Total cost I (DKK)", "mean"),
        Average_total_cost_C=("Total cost C (DKK)", "mean"),

        Average_payment_R=("Electricity payment R (DKK)", "mean"),
        Average_payment_I=("Electricity payment I (DKK)", "mean"),
        Average_payment_C=("Settlement payment C (DKK)", "mean"),

        Average_benefit_vs_R=("Benefit C vs R (DKK)", "mean"),
        Average_benefit_vs_I=("Benefit C vs I (DKK)", "mean"),

        IR_members_vs_R=("IR vs R", "sum"),
        IR_members_vs_I=("IR vs I", "sum")
    )
    .reset_index()
)

print("\n====================================================")
print("TABLE 4 - SUMMARY BY FLEXIBILITY CLASS")
print("====================================================")

display(flexibility_summary.round(3))

flexibility_summary.to_csv(
    TABLES_DIR / "Settlement_Summary_by_Flexibility.csv",
    index=False
)


# ---------------------------------------------------------------------
# 10. BUDGET BALANCE CHECK
# ---------------------------------------------------------------------

# Community net cost from Model C objective
community_net_cost_C = -float(C["objective"])

# Sum of member operating costs
sum_operating_cost_C = individual_df[
    "Operating cost C (DKK)"
].sum()

# Sum of internal settlement payments
sum_settlement_C = individual_df[
    "Settlement payment C (DKK)"
].sum()

# Total allocated cost across members
sum_allocated_cost_C = individual_df[
    "Total cost C (DKK)"
].sum()

budget_difference = (
    sum_allocated_cost_C - community_net_cost_C
)

# The community's grid-related cost is the difference between
# its total cost and its equipment operating cost.
community_grid_cost_C = (
    community_net_cost_C - sum_operating_cost_C
)

settlement_surplus_deficit = (
    sum_settlement_C - community_grid_cost_C
)

budget_df = pd.DataFrame({
    "Metric": [
        "Community equipment operating cost",
        "Community grid-related cost",
        "Sum of individual settlement payments",
        "Community total net cost",
        "Sum of allocated individual total costs",
        "Budget balance difference",
        "Settlement surplus / deficit vs grid cost"
    ],
    "Value (DKK)": [
        sum_operating_cost_C,
        community_grid_cost_C,
        sum_settlement_C,
        community_net_cost_C,
        sum_allocated_cost_C,
        budget_difference,
        settlement_surplus_deficit
    ]
})

print("\n====================================================")
print("TABLE 5 - BUDGET BALANCE CHECK")
print("====================================================")

display(budget_df.round(4))

budget_df.to_csv(
    TABLES_DIR / "Settlement_Budget_Balance.csv",
    index=False
)


# ---------------------------------------------------------------------
# 11. PLOT 1 - INDIVIDUAL TOTAL COST COMPARISON
# ---------------------------------------------------------------------

plot_df = individual_df.sort_values("Consumer").copy()

x = np.arange(len(plot_df))
width = 0.25

fig, ax = plt.subplots(figsize=(15, 6))

ax.bar(
    x - width,
    plot_df["Total cost R (DKK)"],
    width,
    label="Model R"
)

ax.bar(
    x,
    plot_df["Total cost I (DKK)"],
    width,
    label="Model I"
)

ax.bar(
    x + width,
    plot_df["Total cost C (DKK)"],
    width,
    label="Model C"
)

ax.set_xlabel("Consumer")
ax.set_ylabel("Total individual cost (DKK)")
ax.set_title("Individual Total Cost Comparison: R vs I vs C")
ax.set_xticks(x)
ax.set_xticklabels(plot_df["Consumer"], rotation=45, ha="right")
ax.axhline(0, linewidth=0.8)
ax.legend()
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(
    PLOTS_DIR / "Individual_Total_Cost_Comparison.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()


# ---------------------------------------------------------------------
# 12. PLOT 2 - INDIVIDUAL ELECTRICITY PAYMENT COMPARISON
# ---------------------------------------------------------------------

fig, ax = plt.subplots(figsize=(15, 6))

ax.bar(
    x - width,
    plot_df["Electricity payment R (DKK)"],
    width,
    label="Model R"
)

ax.bar(
    x,
    plot_df["Electricity payment I (DKK)"],
    width,
    label="Model I"
)

ax.bar(
    x + width,
    plot_df["Settlement payment C (DKK)"],
    width,
    label="Model C settlement"
)

ax.set_xlabel("Consumer")
ax.set_ylabel("Electricity payment / settlement (DKK)")
ax.set_title("Individual Electricity Payment Comparison: R vs I vs C")
ax.set_xticks(x)
ax.set_xticklabels(plot_df["Consumer"], rotation=45, ha="right")
ax.axhline(0, linewidth=0.8)
ax.legend()
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(
    PLOTS_DIR / "Individual_Electricity_Payment_Comparison.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()


# ---------------------------------------------------------------------
# 13. PLOT 3 - AVERAGE TOTAL COST BY EQUIPMENT CATEGORY
# ---------------------------------------------------------------------

equipment_plot = equipment_summary.dropna(
    subset=["Average_total_cost_R"]
).copy()

x_eq = np.arange(len(equipment_plot))

fig, ax = plt.subplots(figsize=(11, 6))

ax.bar(
    x_eq - width,
    equipment_plot["Average_total_cost_R"],
    width,
    label="Model R"
)

ax.bar(
    x_eq,
    equipment_plot["Average_total_cost_I"],
    width,
    label="Model I"
)

ax.bar(
    x_eq + width,
    equipment_plot["Average_total_cost_C"],
    width,
    label="Model C"
)

ax.set_xlabel("Customer equipment category")
ax.set_ylabel("Average total individual cost (DKK)")
ax.set_title("Average Total Cost by Equipment Category")
ax.set_xticks(x_eq)
ax.set_xticklabels(equipment_plot["Equipment category"], rotation=15)
ax.axhline(0, linewidth=0.8)
ax.legend()
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(
    PLOTS_DIR / "Average_Total_Cost_by_Equipment.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()


# ---------------------------------------------------------------------
# 14. PLOT 4 - AVERAGE ELECTRICITY PAYMENT BY EQUIPMENT CATEGORY
# ---------------------------------------------------------------------

fig, ax = plt.subplots(figsize=(11, 6))

ax.bar(
    x_eq - width,
    equipment_plot["Average_payment_R"],
    width,
    label="Model R"
)

ax.bar(
    x_eq,
    equipment_plot["Average_payment_I"],
    width,
    label="Model I"
)

ax.bar(
    x_eq + width,
    equipment_plot["Average_payment_C"],
    width,
    label="Model C settlement"
)

ax.set_xlabel("Customer equipment category")
ax.set_ylabel("Average electricity payment / settlement (DKK)")
ax.set_title("Average Electricity Payment by Equipment Category")
ax.set_xticks(x_eq)
ax.set_xticklabels(equipment_plot["Equipment category"], rotation=15)
ax.axhline(0, linewidth=0.8)
ax.legend()
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(
    PLOTS_DIR / "Average_Electricity_Payment_by_Equipment.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()

# ---------------------------------------------------------------------
# 15. PLOT 5 - TOTAL COST BY EQUIPMENT CATEGORY
# ---------------------------------------------------------------------

# Calculate total costs (sum across members) for each equipment category
equipment_total_cost = (
    individual_df
    .groupby("Equipment category")
    .agg(
        Total_cost_R=("Total cost R (DKK)", "sum"),
        Total_cost_I=("Total cost I (DKK)", "sum"),
        Total_cost_C=("Total cost C (DKK)", "sum")
    )
    .reindex(equipment_order)
    .dropna(subset=["Total_cost_R"])
    .reset_index()
)

x_total = np.arange(len(equipment_total_cost))

fig, ax = plt.subplots(figsize=(11, 6))

ax.bar(
    x_total - width,
    equipment_total_cost["Total_cost_R"],
    width,
    label="Model R"
)

ax.bar(
    x_total,
    equipment_total_cost["Total_cost_I"],
    width,
    label="Model I"
)

ax.bar(
    x_total + width,
    equipment_total_cost["Total_cost_C"],
    width,
    label="Model C"
)

ax.set_xlabel("Customer equipment category")
ax.set_ylabel("Total cost (DKK)")
ax.set_title("Total Cost by Equipment Category")
ax.set_xticks(x_total)
ax.set_xticklabels(
    equipment_total_cost["Equipment category"],
    rotation=15
)
ax.axhline(0, linewidth=0.8)
ax.legend()
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(
    PLOTS_DIR / "Total_Cost_by_Equipment_Category.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()


# ---------------------------------------------------------------------
# 16. PLOT 6 - TOTAL ELECTRICITY PAYMENT BY EQUIPMENT CATEGORY
# ---------------------------------------------------------------------

payment_by_equipment = (
    individual_df
    .groupby("Equipment category")
    .agg(
        Total_payment_R=("Electricity payment R (DKK)", "sum"),
        Total_payment_I=("Electricity payment I (DKK)", "sum"),
        Total_payment_C=("Settlement payment C (DKK)", "sum")
    )
    .reindex(equipment_order)
    .dropna(subset=["Total_payment_R"])
    .reset_index()
)

x_payment = np.arange(len(payment_by_equipment))

fig, ax = plt.subplots(figsize=(11, 6))

ax.bar(
    x_payment - width,
    payment_by_equipment["Total_payment_R"],
    width,
    label="Model R"
)

ax.bar(
    x_payment,
    payment_by_equipment["Total_payment_I"],
    width,
    label="Model I"
)

ax.bar(
    x_payment + width,
    payment_by_equipment["Total_payment_C"],
    width,
    label="Model C"
)

ax.set_xlabel("Customer equipment category")
ax.set_ylabel("Total electricity payment (DKK)")
ax.set_title("Total Electricity Payment by Equipment Category")
ax.set_xticks(x_payment)
ax.set_xticklabels(
    payment_by_equipment["Equipment category"],
    rotation=15
)
ax.axhline(0, linewidth=0.8)
ax.legend()
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(
    PLOTS_DIR / "Total_Electricity_Payment_by_Equipment_Category.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()

# ---------------------------------------------------------------------
# 15. FINAL SUMMARY
# ---------------------------------------------------------------------

print("\n====================================================")
print("SETTLEMENT ANALYSIS COMPLETED")
print("====================================================")

print(f"Number of consumers: {number_members}")

print(
    f"Members individually rational vs R: "
    f"{IR_R_count}/{number_members}"
)

print(
    f"Members individually rational vs I: "
    f"{IR_I_count}/{number_members}"
)

print(
    f"Community net cost C: "
    f"{community_net_cost_C:.3f} DKK"
)

print(
    f"Sum of individual allocated costs C: "
    f"{sum_allocated_cost_C:.3f} DKK"
)

print(
    f"Budget balance difference: "
    f"{budget_difference:.6f} DKK"
)

print(
    f"Sum of internal settlement payments: "
    f"{sum_settlement_C:.3f} DKK"
)

print("\nTables saved in:", TABLES_DIR)
print("Plots saved in:", PLOTS_DIR)

print("\nAll comparison calculations and plots are complete.")


# In[ ]:




