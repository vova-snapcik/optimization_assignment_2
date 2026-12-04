# Question 3 — Stochastic pricing under uncertain member preferences

This report describes the implemented scenario models and the experiments saved in `results/Q3/`. All comparisons use the same definitions of community cost, member IR benchmark, cap exceedance, and budget balance unless the model variation explicitly changes that feature.

## 1. Models and modelling choices

Each stochastic model chooses one 24-hour community price vector before preference uncertainty is observed. Member decisions, grid-interface imports/exports, cap exceedance, and payments are indexed by joint scenario. Member responses are represented by their KKT conditions, with SOS1 complementarity pairs; the resulting model is a mixed-integer linear optimization model.

The risk-neutral base model minimizes expected community welfare plus a penalty on expected IR slack. Expected budget balance is imposed as an equality. Individual rationality is measured against each member's better deterministic Q2 benchmark (R or I); it is represented by one nonnegative slack per member, penalized at \(\rho=1000\) DKK per DKK of violation. Thus budget balance is exact in expectation in the optimization model, while IR is encouraged in expectation and its residual slack is reported. The import cap remains soft in the base model and is penalized using the contract penalty.

Two additional constrained representations were implemented at N=5:

1. **Mean/CVaR objective:** replace expected welfare with \((1-\lambda)\mathbb E[W]+\lambda\operatorname{CVaR}_{0.9}(W)\); the tested constrained point is \(\lambda=0.5\). Expected budget balance and soft expected IR remain in force.
2. **Joint chance-constrained cap:** require the hourly cap to hold jointly across the 24 hours in at least \(1-\varepsilon\) of training scenarios. Tests with expected budget balance and soft expected IR were run at \(\varepsilon=0\) and 0.2. The chance constraint adds a binary indicator per scenario and hourly linking constraints.

The expected-constraint base and its N=3, 5, and 10 study use the same nested draws from seed 42. A hard expected-IR version was attempted at N=5, but it found no incumbent within 300 seconds; that is not proof of infeasibility. The report therefore uses the explicitly stated soft-IR formulation and labels its time-limited results.

For 16 members and 24 hours, the N=5 expected-properties base model had 34,200 variables, 24,457 rows and 15,440 SOS1 pairs; N=10 had 68,360 variables, 48,897 rows and 30,880 SOS1 pairs. The dominant KKT system scales as \(O(N\,|\mathcal N|\,24)\). CVaR adds O(N) variables/constraints; the joint chance constraint adds N scenario indicators and O(24N) linking constraints.

## 2. Deterministic baseline and validation

The Q2 deterministic cap-only result on expected (unscaled) parameters has community cost 372.162434 DKK/day. The Q3 one-scenario limit with \(\theta=1\) reproduces that cost to within \(4\times10^{-13}\) DKK/day, validating the data and deterministic limiting case.

For a like-for-like price-properties reference, an additional one-scenario Q3 baseline was solved directly on the expected parameters with expected BB and soft expected IR. It returned cost 382.809 DKK/day, IR slack 11.086 DKK/day, a 96.75% MIP gap after 300.38 seconds, and an OOS mean cost of 842.941 DKK/day on the shared 100 test scenarios. This is the deterministic anchor for the constrained stochastic policies; it is also a time-limited incumbent.

## 3. Evaluation protocol and saved scenarios

The base sample-size study uses N=3, 5, and 10 with seed 42; the samples are nested because the same pseudorandom stream is used. Each of the main N=5 policy comparisons uses the same five training scenarios. Out-of-sample results use 100 joint scenarios with seed 2026 for every policy. The exact generated scenario inputs are saved in `scenarios_in_sample_N3_seed42.csv`, `scenarios_in_sample_N5_seed42.csv`, `scenarios_in_sample_N10_seed42.csv`, and `scenarios_out_of_sample_N100_seed2026.csv`.

Costs are reported as connection-point cost plus member private cost; payments are transfers and are not added to community welfare. The out-of-sample evaluator also measures cap exceedance, budget deficit, and member IR violations against the deterministic Q2 R/I benchmark. It solves each member's response independently at the posted prices, so its response selection can differ from the KKT model when members are indifferent.

## 4. Accuracy against sample size: expected-properties risk-neutral base

The base objective is \(\mathbb E[W]+1000\sum_i s_i\), where \(s_i\) is the expected IR slack for member i. The reported objective value includes this penalty; community cost is shown separately.

| N | In-sample target objective | Mean community cost | Mean connection | Mean private | IR slack | Cap violations | MIP gap | Solve time (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | 19,367.023 | 390.919 | 204.702 | 186.217 | 18.976 | 2/3 | 98.06% | 300.45 |
| 5 | 88,173.671 | 387.324 | 194.086 | 193.238 | 87.786 | 5/5 | 99.57% | 300.44 |
| 10 | 74,824.234 | 462.304 | 281.873 | 180.430 | 74.362 | 10/10 | 99.50% | 300.25 |

| N | OOS achieved objective | Mean cost | OOS p90 | OOS CVaR90 | Mean connection | Mean private | Cap violations | Mean exceedance (kWh) | Budget-deficit paths | Members violating expected IR | Expected IR slack |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | 17,395.553 | 858.485 | 925.329 | 954.277 | 741.161 | 117.323 | 100/100 | 50.656 | 100/100 | 9/16 | 16.537 |
| 5 | 86,119.201 | 708.188 | 761.216 | 793.741 | 547.258 | 160.930 | 100/100 | 35.105 | 100/100 | 8/16 | 85.411 |
| 10 | 73,001.925 | 728.310 | 789.876 | 817.791 | 575.650 | 152.661 | 100/100 | 38.446 | 100/100 | 14/16 | 72.274 |

Increasing N from 3 to 5 improved the observed OOS costs and cap exceedance; increasing from 5 to 10 did not. These results do not establish convergence: every optimization stopped at the 300-second limit with a gap above 98%, so each row is a feasible incumbent rather than a certified optimum. The extra scenario from N=5 to 10 doubled the model size, while the configured solve time remained 300 seconds.

A solver-focus diagnostic was run for N=5 to see whether additional search time or a different Gurobi focus would reduce the gap. With MIPFocus=2 and a 900-second limit, the incumbent had expected community cost 390.226 DKK/day and expected IR slack 52.506 DKK/day, but the MIP gap was still 99.29%. Its mean cost on the common 100 OOS scenarios was 959.148 DKK/day (p90 1,013.085; CVaR90 1,037.152), substantially worse than the original 300-second N=5 incumbent. With MIPFocus=3 and a 300-second limit, the gap was 99.58%, expected community cost 476.179 DKK/day, and expected IR slack 88.177 DKK/day. These tuning runs did not improve solve quality and are not used in the model comparisons. Their detailed outputs are saved with the `focus2_tl900` and `focus3` suffixes in `results/Q3/`.

## 5. Risk and constraint-representation sensitivity at N=5

All rows below use the same five training scenarios and 100 test scenarios. The objective includes the \(\rho=1000\) expected-IR-slack penalty. For CVaR, the targeted in-sample objective is \(0.5\mathbb E[W]+0.5\operatorname{CVaR}_{0.9}(W)+1000\sum_i s_i\); the OOS value is computed from the achieved test distribution and OOS expected-IR slack. For chance models, the objective is expected welfare plus the slack penalty; cap satisfaction is a separate constraint.

| Representation | In-sample total cost mean / p90 | In-sample connection mean / p90 | In-sample private mean / p90 | OOS total mean / p90 / CVaR90 | OOS connection mean / p90 | OOS private mean / p90 |
|---|---:|---:|---:|---:|---:|---:|
| Deterministic expected-parameter baseline | 382.809 / 382.809 | 196.609 / 196.609 | 186.201 / 186.201 | 842.941 / 900.087 / 927.984 | 726.098 / 783.244 | 116.843 / 116.843 |
| Risk-neutral base, expected BB + soft IR | 387.324 / 399.689 | 194.086 / 202.398 | 193.238 / 197.290 | 708.188 / 761.216 / 793.741 | 547.258 / 600.286 | 160.930 / 160.930 |
| CVaR, \(\lambda=0.5\), expected BB + soft IR | 421.410 / 437.404 | 242.984 / 258.251 | 178.426 / 179.155 | 737.240 / 791.500 / 820.205 | 588.526 / 642.787 | 148.714 / 148.714 |
| Chance cap, \(\varepsilon=0\), expected BB + soft IR | 419.718 / 492.033 | 213.725 / 282.582 | 205.993 / 211.126 | 640.042 / 698.978 / 722.705 | 455.652 / 516.322 | 184.389 / 186.691 |
| Chance cap, \(\varepsilon=0.2\), expected BB + soft IR | 412.072 / 446.844 | 196.644 / 230.499 | 215.427 / 218.198 | 587.463 / 643.916 / 670.050 | 408.813 / 465.260 | 178.649 / 178.714 |

| Representation | Target objective, IS → OOS achieved | In-sample IR slack; cap violations | Status; MIP gap; time | OOS cap violations; mean exceedance | OOS budget-deficit paths | OOS members violating expected IR; slack |
|---|---|---|---|---|---|---|
| Deterministic expected-parameter baseline | 11,468.447 → 13,517.287 | 11.086; 1/1 | SUBOPT(9); 96.75%; 300.38 s | 100/100; 48.168 kWh | 100/100 | 8/16; 12.674 DKK/day |
| Risk-neutral base, expected BB + soft IR | 88,173.671 → 86,119.201 | 87.786; 5/5 | SUBOPT(9); 99.57%; 300.44 s | 100/100; 35.105 kWh | 100/100 | 8/16; 85.411 DKK/day |
| CVaR, \(\lambda=0.5\), expected BB + soft IR | 58,823.104 → 57,086.958 | 58.393; 5/5 | SUBOPT(9); 99.36%; 300.86 s | 100/100; 39.351 kWh | 100/100 | 8/16; 56.308 DKK/day |
| Chance cap, \(\varepsilon=0\), expected BB + soft IR | 119,697.599 → 117,422.138 | 119.278; 0/5 | SUBOPT(9); 99.69%; 300.15 s | 100/100; 26.500 kWh | 100/100 | 9/16; 116.782 DKK/day |
| Chance cap, \(\varepsilon=0.2\), expected BB + soft IR | 109,179.800 → 106,793.572 | 108.768; 1/5 | SUBOPT(9); 99.66%; 300.66 s | 100/100; 22.001 kWh | 100/100 | 9/16; 106.206 DKK/day |

The chance constraint met its in-sample target at both tested epsilon values, but every OOS path exceeded the cap. Epsilon 0.2 had the best OOS cost and exceedance among these constrained variants for this seed. The CVaR point did not improve the OOS tail relative to the constrained base. These comparisons are provisional because all four constrained solves stopped with gaps above 99%.

Constrained sensitivity points \(\lambda=1\) and \(\varepsilon=0.4\) found no incumbent within 300 seconds. Separate CVaR and chance sweeps without expected BB/IR are saved for exploratory comparison, but they are not substitutes for the expected-properties base results.

## 6. Constraint outcomes and interpretation

Expected budget balance is enforced in the training model, but every OOS path has a budget deficit under the independent member-LP response evaluation. Expected IR is soft by design; positive slack is reported rather than hidden. The hard expected-IR attempt at N=5 timed out without an incumbent, so neither infeasibility nor a satisfactory hard-IR price vector has been established.

The out-of-sample cap failure is consistent across the base and tested constrained variants: all 100 test paths exceed the cap, even where an in-sample chance constraint is satisfied. The finite-sample chance guarantee does not by itself ensure the target frequency on unseen preferences.

The deterministic Q2 cap-only cost is 372.162 DKK/day, while the deterministic expected-properties Q3 incumbent costs 382.809 DKK/day. The latter is the more comparable anchor for models that enforce expected budget balance and IR. Stochastic models choose prices against preference scenarios, and the OOS evaluator can select a different optimal member response than the KKT model. This tie-breaking difference can affect costs, imports, payments, and measured violations.

## 7. Files and reproducibility

The deterministic expected-parameter model is `q3_deterministic_expected_baseline.py`. The expected-properties sample-size runner is `q3_expected_constraints_experiment.py`; it accepts N and `hard` or `soft` IR mode. The constrained CVaR/chance runner is `q3_constrained_variant_experiment.py`. The out-of-sample evaluator accepts price filename, output filename, scenario count, and seed. `summarize_q3_comparison.py` writes the detailed comparison CSV, while `plot_q3_results.py` writes the OOS summary CSV and cost-risk figure.

The full comparison data are in `results/Q3/q3_expected_constraint_comparison.csv` and `results/Q3/q3_oos_comparison_summary.csv`; the plotted comparison is `results/Q3/fig_q3_oos_cost_risk.png`.

## 8. Submission caveat

The required model structures and evaluation protocol are implemented, including expected BB/soft IR, CVaR, a joint chance constraint, a deterministic expected-parameter baseline, nested sample sizes, and 100 common OOS scenarios. However, the expected-constraint base and constrained variants did not converge to the configured MIP tolerance. Present them as time-limited feasible incumbents, report the large gaps, and avoid claims of convergence or optimality. If the assignment requires a proven hard-IR solution, that item remains unresolved by the current solver runs.
