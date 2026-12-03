"""Question 2: the dynamic-pricing model DP^x as ONE parametrized MILP.

Bilevel structure (optimistic / strong-Stackelberg solution concept)
    upper level  manager chooses hourly prices x_t (same for all members) and, anticipating the members' reactions, the
                 community's exchange P_imp, P_exp, e  (P_imp - P_exp = sum_i q_it, e_t >= P_imp_t - cap_t)
                 objective: community cost = connection-point cost + members' private costs (payments are transfers)
    lower level  member i: min  sum_t x_t q_it + c^L_i sum_t (dp_it + dm_it) + c^PV g_it       (an LP, q buys AND sells at x_t)
                 s.t. 0<=dp<=hi-ref, 0<=dm<=ref-lo, sum(dp-dm) >= Emin - sum(ref), PV, battery (cyclic)
                 (l = ref + dp - dm is eliminated; q = l + ch - dis - g)

Single-level MILP
    1. lower level replaced by its KKT conditions: primal feasibility, dual feasibility (reduced costs r_j = c_j(x) - A_j'u >= 0),
       complementarity y_j r_j = 0 and u_k s_k = 0, written as SOS1 pairs (no big-M needed; bounds on u, r only tighten);
    2. the bilinear payment x_t q_it is replaced by strong duality: member i's total cost  sum_t x_t q_it + private_i
       = sum_t x_t ref_t + b'u_i  (linear in x and the duals);  hence  payment_i = sum_t x_t ref_t + b'u_i - private_i.
Variants (switches):  bb (budget balance: sum_i payment_i = connection-point cost),  ir in {None,"R","I","best"} (member cost
under DP <= its cost in the benchmark; "best" = min of R and I), ir_soft (slack s_i >= 0 penalised by rho, so that the model stays
feasible and the members that cannot be satisfied are identified by s_i > 0), and a mean/CVaR objective controlled by
risk_weight in [0,1] and cvar_alpha in (0,1). A scenario-level joint chance constraint on the hourly import cap is
controlled by chance_epsilon in [0,1].
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import gurobipy as gp
import numpy as np
from gurobipy import GRB

from .community_model import solve as solve_base
from .data_loader import CommunityData, InputData


@dataclass
class DPResult:
    variant: str
    status: str
    cost: float                      # community cost = connection cost + private costs (the welfare measure, DKK/day)
    x: np.ndarray                    # posted prices
    members: list[str]
    load: np.ndarray
    ref: np.ndarray
    q: np.ndarray
    P_imp: np.ndarray
    P_exp: np.ndarray
    cap: np.ndarray
    member_cost: np.ndarray          # cost under DP (payment + private)
    payment: np.ndarray
    private: np.ndarray
    bench: np.ndarray | None
    slack: np.ndarray                # IR violation (DKK/day), 0 if met
    conn_cost: float
    mip_gap: float
    solve_time: float
    n_bin_pairs: int
    n_vars: int
    n_cons: int
    extra: dict = field(default_factory=dict)
   

    @property
    def budget(self) -> float:
        """Manager's profit = payments collected - connection-point cost."""
        return float(self.payment.sum() - self.conn_cost)

    @property
    def exceedance(self) -> np.ndarray:
        return np.maximum(self.P_imp - self.cap, 0.0)


def benchmark_costs(com: CommunityData, which: str, beta=None, alpha=None, cap_scale=1.0) -> np.ndarray:
    R = solve_base(com, "R", beta, alpha, cap_scale)
    I = solve_base(com, "I", beta, alpha, cap_scale)
    cR = np.array([sum(R.cost_member[c].values()) for c in R.members])
    cI = np.array([sum(I.cost_member[c].values()) for c in I.members])
    return {"R": cR, "I": cI, "best": np.minimum(cR, cI)}[which]


def solve_sdp(
    com: CommunityData,
    bb: bool = False,
    ir: str | None = None,
    ir_soft: bool = True,
    rho: float = 1e3,
    beta: float | None = None,
    alpha: float | None = None,
    cap_scale: float = 1.0,
    x_bounds: tuple[float, float] = (0.0, 13.0),
    objective: str = "welfare",
    risk_weight: float = 0.0,
    cvar_alpha: float = 0.9,
    chance_epsilon: float | None = None,
    max_total_slack: float | None = None,
    time_limit: float = 600,
    mip_gap: float = 1e-5,
    threads: int = 0,
    mip_focus: int = 0,
    mccormick: bool = True,
    fix_load: np.ndarray | None = None,
    verbose: bool = False,
    name: str | None = None,
    scenario_members: list[list[InputData]] | None = None,
) -> dict:
    if not 0.0 <= risk_weight <= 1.0:
        raise ValueError("risk_weight must lie in [0, 1]")
    if not 0.0 < cvar_alpha < 1.0:
        raise ValueError("cvar_alpha must lie in (0, 1)")
    if chance_epsilon is not None and not 0.0 <= chance_epsilon <= 1.0:
        raise ValueError("chance_epsilon must lie in [0, 1]")

    k = com.contract
    beta = k.tariff_discount_ratio if beta is None else beta
    alpha = k.penalty_DKK_per_kWh if alpha is None else alpha
    cap = cap_scale * np.asarray(k.capacity_limit_kW, float)
    p, ti, te, disc = com.energy_price, com.import_tariff, com.export_tariff, 1 - beta
    mem = com.members

    scenario_sets = (
        scenario_members
        if scenario_members is not None
        else [com.members]
    )
    n_scenarios = len(scenario_sets)

    N, T = range(len(mem)), range(24)
    S = range(n_scenarios)
    bench = benchmark_costs(com, ir, beta, alpha, cap_scale) if ir else None

    m = gp.Model("DP")
    m.Params.OutputFlag = 1 if verbose else 0
    m.Params.TimeLimit = time_limit
    m.Params.MIPGap = mip_gap
    m.Params.Threads = threads
    m.Params.MIPFocus = mip_focus
    X = m.addVars(T, lb=x_bounds[0], ub=x_bounds[1], name="x")
    Pimp = m.addVars(S, T, lb=0, name="Pimp")
    Pexp = m.addVars(S, T, lb=0, name="Pexp")
    E = m.addVars(S, T, lb=0, name="exc")

    Y: dict = {}            # (i, name, t) -> primal var
    q_expr, priv, dual_obj, const_x = {}, {}, {}, {}
    npairs = 0
    BIGU = 40.0

    for s in S:
        mem_s = scenario_sets[s]
        for i, d in enumerate(mem_s):
            ref, lo, hi = d.reference_load, d.load_lower_kWh, d.load_upper_kWh
            c0: dict = {}                       # cost of var (excluding x)
            cx: dict = {}                       # coefficient of x_t in the cost of var
            y: dict = {}
            y_lb: dict = {}
            y_ub: dict = {}
            def newvar(nm, t, ub, c, coef):
                key = (nm, t)
                lower = 0.0
                upper = GRB.INFINITY if ub is None else float(ub)
                v = m.addVar(lb=lower, ub=upper, name=f"{nm}_{s}_{i}_{t}")
                y[key] = v
                y_lb[key] = lower
                y_ub[key] = upper
                c0[key] = c
                cx[key] = coef
                return v
            for t in T:
                newvar("dp", t, float(hi[t] - ref[t]), d.linear_disutility, +1)
                newvar("dm", t, float(ref[t] - lo[t]), d.linear_disutility, -1)
                if d.has_pv:
                    newvar("g", t, float(d.pv_available[t]), d.pv_marginal_cost, -1)
                if d.has_battery:
                    newvar("ch", t, float(d.battery_max_charge_kW), 0.0, +1)
                    newvar("dis", t, float(d.battery_max_discharge_kW), 0.0, -1)
                    newvar("soc", t, float(d.battery_capacity_kWh), 0.0, 0)
            if fix_load is not None:            # members' flexible-load schedule imposed (e.g. that of C): dp, dm fixed
                for t in T:
                    dev = float(fix_load[i][t] - ref[t])
                    dp_value = max(dev, 0.0)
                    dm_value = max(-dev, 0.0)
                    y[("dp", t)].lb = y[("dp", t)].ub = dp_value
                    y[("dm", t)].lb = y[("dm", t)].ub = dm_value
                    y_lb[("dp", t)] = y_ub[("dp", t)] = dp_value
                    y_lb[("dm", t)] = y_ub[("dm", t)] = dm_value
            # constraints: (coeffs {key: a}, sense, rhs)
            rows = []
            for t in T:
                rows.append(({("dp", t): -1.0}, ">=", -(hi[t] - ref[t])))
                rows.append(({("dm", t): -1.0}, ">=", -(ref[t] - lo[t])))
                if d.has_pv:
                    rows.append(({("g", t): -1.0}, ">=", -d.pv_available[t]))
                if d.has_battery:
                    rows.append(({("ch", t): -1.0}, ">=", -d.battery_max_charge_kW))
                    rows.append(({("dis", t): -1.0}, ">=", -d.battery_max_discharge_kW))
                    rows.append(({("soc", t): -1.0}, ">=", -d.battery_capacity_kWh))
                    eq = {("soc", t): 1.0, ("ch", t): -d.battery_charging_efficiency, ("dis", t): 1.0 / d.battery_discharging_efficiency}
                    if t > 0:
                        eq[("soc", t - 1)] = -1.0
                    rows.append((eq, "=", d.battery_initial_soc_kWh if t == 0 else 0.0))
            rows.append(({**{("dp", t): 1.0 for t in T}, **{("dm", t): -1.0 for t in T}}, ">=", d.min_daily_energy_kWh - float(ref.sum())))
            if d.has_battery:
                rows.append(({("soc", 23): 1.0}, "=", d.battery_initial_soc_kWh))

            # primal feasibility, multipliers, complementarity on constraints
            u_list, colsum = [], {key: gp.LinExpr() for key in y}
            for kk, (coef, sense, rhs) in enumerate(rows):
                lhs = gp.quicksum(a * y[key] for key, a in coef.items())
                if sense == "=":
                    u = m.addVar(
                        lb=-BIGU,
                        ub=BIGU,
                        name=f"u_{s}_{i}_{kk}",
                    )
                    m.addConstr(lhs == rhs)
                else:
                    u = m.addVar(
                        lb=0,
                        ub=BIGU,
                        name=f"u_{s}_{i}_{kk}",
                    )
                    # The inequality slack equals lhs-rhs. Bound it using
                    # the primal variables' finite bounds so SOS1
                    # reformulations do not introduce an unbounded M value.
                    lhs_ub = sum(
                        a * (y_ub[key] if a >= 0 else y_lb[key])
                        for key, a in coef.items()
                    )
                    slack_ub = max(0.0, float(lhs_ub - rhs))
                    slack_var = m.addVar(
                        lb=0,
                        ub=slack_ub,
                        name=f"slack_{s}_{i}_{kk}",
                    )
                    m.addConstr(lhs - slack_var == rhs)
                    m.addSOS(GRB.SOS_TYPE1, [u, slack_var], [1, 2])
                    npairs += 1
                u_list.append((u, rhs))
                for key, a in coef.items():
                    colsum[key] += a * u
            # dual feasibility + complementarity on variables
            for key, v in y.items():
                t = key[1]
                r = m.addVar(lb=0, ub=BIGU, name=f"r_{s}_{i}_{key[0]}_{t}")
                m.addConstr(r == c0[key] + cx[key] * X[t] - colsum[key])
                m.addSOS(GRB.SOS_TYPE1, [v, r], [1, 2])
                npairs += 1
            priv[s,i] = gp.quicksum(c0[key] * v for key, v in y.items())
            dual_obj[s,i] = gp.quicksum(rhs * u for u, rhs in u_list)
            const_x[s,i] = gp.quicksum(X[t] * ref[t] for t in T)
            q_expr[s,i] = {t: ref[t] + y[("dp", t)] - y[("dm", t)]
                        + (y[("ch", t)] - y[("dis", t)] if d.has_battery else 0)
                        - (y[("g", t)] if d.has_pv else 0) for t in T}
            Y[s,i] = y

        # upper level
    conn_by_s = {}
    cap_violation = (
        m.addVars(S, vtype=GRB.BINARY, name="cap_violation")
        if chance_epsilon is not None
        else None
    )

    for s in S:
        for t in T:
            m.addConstr(
                Pimp[s, t] - Pexp[s, t]
                == gp.quicksum(q_expr[s, i][t] for i in N)
            )
            m.addConstr(E[s, t] >= Pimp[s, t] - cap[t])
            if cap_violation is not None:
                import_upper_bound = sum(
                    float(d.load_upper_kWh[t])
                    + (float(d.battery_max_charge_kW) if d.has_battery else 0.0)
                    for d in scenario_sets[s]
                )
                big_m = max(0.0, import_upper_bound - float(cap[t]))
                m.addConstr(
                    Pimp[s, t] <= cap[t] + big_m * cap_violation[s]
                )

        if cap_violation is not None:
            m.addConstr(
                gp.quicksum(cap_violation[s] for s in S) / n_scenarios
                <= chance_epsilon
            )

        conn_by_s[s] = gp.quicksum(
            p[t] * (Pimp[s, t] - Pexp[s, t])
            + disc * (ti * Pimp[s, t] + te * Pexp[s, t])
            + alpha * E[s, t]
            for t in T
        )
    member_cost = {
    (s, i): const_x[s, i] + dual_obj[s, i]
    for s in S
    for i in N
}               # strong duality
    if mccormick:
        xl, xu = x_bounds

        for s in S:
            for i, d in enumerate(scenario_sets[s]):
                ql = (
                    d.load_lower_kWh
                    - (d.battery_max_discharge_kW if d.has_battery else 0.0)
                    - (d.pv_available if d.has_pv else 0.0)
                )
                qu = (
                    d.load_upper_kWh
                    + (d.battery_max_charge_kW if d.has_battery else 0.0)
                )

                ws = []
                for t in T:
                    w = m.addVar(
                        lb=-GRB.INFINITY,
                        name=f"w_{s}_{i}_{t}",
                    )
                    q = q_expr[s, i][t]

                    m.addConstr(w >= xl * q + X[t] * ql[t] - xl * ql[t])
                    m.addConstr(w >= xu * q + X[t] * qu[t] - xu * qu[t])
                    m.addConstr(w <= xu * q + X[t] * ql[t] - xu * ql[t])
                    m.addConstr(w <= xl * q + X[t] * qu[t] - xl * qu[t])
                    ws.append(w)

                m.addConstr(
                    gp.quicksum(ws) + priv[s, i] == member_cost[s, i]
                )
        prob = 1.0 / n_scenarios

    payment = {
        (s, i): member_cost[s, i] - priv[s, i]
        for s in S
        for i in N
    }

    if bb:
        expected_payments = gp.quicksum(
            prob * payment[s, i]
            for s in S
            for i in N
        )
        expected_connection_cost = gp.quicksum(
            prob * conn_by_s[s]
            for s in S
        )
        m.addConstr(expected_payments == expected_connection_cost)

    slack = {}
    if ir:
        for i in N:
            slack[i] = m.addVar(
                lb=0,
                ub=(GRB.INFINITY if ir_soft else 0.0),
                name=f"irslack_{i}",
            )
            expected_member_cost = gp.quicksum(
                prob * member_cost[s, i]
                for s in S
            )
            m.addConstr(
                expected_member_cost <= float(bench[i]) + slack[i]
            )

    welfare_by_s = {
        s: conn_by_s[s] + gp.quicksum(priv[s, i] for i in N)
        for s in S
    }

    welfare_cost = gp.quicksum(
    prob * welfare_by_s[s]
    for s in S
)
    cvar_cost = None
    if risk_weight > 0.0:
        cvar_eta = m.addVar(lb=-GRB.INFINITY, name="cvar_eta")
        cvar_excess = m.addVars(S, lb=0.0, name="cvar_excess")
        for s in S:
            m.addConstr(cvar_excess[s] >= welfare_by_s[s] - cvar_eta)
        cvar_cost = cvar_eta + gp.quicksum(
            prob * cvar_excess[s] / (1.0 - cvar_alpha)
            for s in S
        )
    risk_adjusted_cost = (
        (1.0 - risk_weight) * welfare_cost + risk_weight * cvar_cost
        if cvar_cost is not None
        else welfare_cost
    )
    if ir and max_total_slack is not None:
        m.addConstr(gp.quicksum(slack.values()) <= max_total_slack)
    if ir and objective == "slack":            # stage 1: smallest total IR violation
        m.setObjective(gp.quicksum(slack.values()) + 1e-4 * welfare_cost, GRB.MINIMIZE)
    else:                                       # welfare, IR slack penalised by rho (or capped by max_total_slack)
        m.setObjective(risk_adjusted_cost + (rho * gp.quicksum(slack.values()) if ir and max_total_slack is None else 0), GRB.MINIMIZE)

    t0 = time.time()
    m.optimize()
    wall = time.time() - t0
    label = name or "SDP"
    member_ids = [d.consumer_id for d in scenario_sets[0]]

    if m.SolCount == 0:
        status = {
            GRB.INFEASIBLE: "INFEASIBLE",
            GRB.TIME_LIMIT: "TIME_LIMIT_NO_SOL",
            GRB.INF_OR_UNBD: "INF_OR_UNBD",
        }.get(m.Status, str(m.Status))

        return {
            "label": label,
            "status": status,
            "x": np.full(24, np.nan),
            "scenario_cost": np.full(n_scenarios, np.nan),
            "scenario_connection_cost": np.full(n_scenarios, np.nan),
            "scenario_import": np.full((n_scenarios, 24), np.nan),
            "scenario_export": np.full((n_scenarios, 24), np.nan),
            "scenario_exceedance": np.full((n_scenarios, 24), np.nan),
            "scenario_member_cost": np.full((n_scenarios, len(N)), np.nan),
            "scenario_payment": np.full((n_scenarios, len(N)), np.nan),
            "scenario_private_cost": np.full((n_scenarios, len(N)), np.nan),
            "scenario_net_import": np.full((n_scenarios, len(N), 24), np.nan),
            "scenario_load": np.full((n_scenarios, len(N), 24), np.nan),
            "scenario_reference_load": np.full((n_scenarios, len(N), 24), np.nan),
            "expected_ir_slack": np.full(len(N), np.nan),
            "expected_cost": np.nan,
            "cvar_cost": np.nan,
            "risk_weight": risk_weight,
            "cvar_alpha": cvar_alpha,
            "chance_epsilon": chance_epsilon,
            "mip_gap": np.nan,
            "solve_time": wall,
            "n_vars": m.NumVars,
            "n_constraints": m.NumConstrs,
        }

    ev = lambda e: e.getValue() if hasattr(e, "getValue") else float(e)

    x_values = np.array([X[t].X for t in T])
    reference_load = np.array([
        [d.reference_load for d in scenario_sets[s]]
        for s in S
    ])
    load_values = np.array([
        [
            [
                d.reference_load[t]
                + Y[s, i][("dp", t)].X
                - Y[s, i][("dm", t)].X
                for t in T
            ]
            for i, d in enumerate(scenario_sets[s])
        ]
        for s in S
    ])
    net_import = np.array([
        [
            [ev(q_expr[s, i][t]) for t in T]
            for i in N
        ]
        for s in S
    ])
    member_cost_values = np.array([
        [ev(member_cost[s, i]) for i in N]
        for s in S
    ])
    payment_values = np.array([
        [ev(payment[s, i]) for i in N]
        for s in S
    ])
    private_cost_values = np.array([
        [ev(priv[s, i]) for i in N]
        for s in S
    ])
    import_values = np.array([
        [Pimp[s, t].X for t in T]
        for s in S
    ])
    export_values = np.array([
        [Pexp[s, t].X for t in T]
        for s in S
    ])
    connection_cost_values = np.array([
        ev(conn_by_s[s])
        for s in S
    ])
    scenario_cost_values = np.array([
        connection_cost_values[s] + private_cost_values[s].sum()
        for s in S
    ])

    return {
        "label": label,
        "status": "OPTIMAL" if m.Status == GRB.OPTIMAL else f"SUBOPT({m.Status})",
        "x": x_values,
        "scenario_cost": scenario_cost_values,
        "scenario_connection_cost": connection_cost_values,
        "scenario_import": import_values,
        "scenario_export": export_values,
        "scenario_exceedance": np.maximum(
            import_values - cap[np.newaxis, :],
            0.0,
        ),
        "scenario_member_cost": member_cost_values,
        "scenario_payment": payment_values,
        "scenario_private_cost": private_cost_values,
        "scenario_net_import": net_import,
        "scenario_load": load_values,
        "scenario_reference_load": reference_load,
        "expected_ir_slack": np.array([
            slack[i].X for i in N
        ]) if ir else np.zeros(len(N)),
        "expected_cost": float(np.mean(scenario_cost_values)),
        "cvar_cost": (
            float(cvar_cost.getValue()) if cvar_cost is not None else None
        ),
        "risk_weight": risk_weight,
        "cvar_alpha": cvar_alpha,
        "chance_epsilon": chance_epsilon,
        "mip_gap": m.MIPGap,
        "solve_time": wall,
        "n_vars": m.NumVars,
        "n_constraints": m.NumConstrs,
    }
