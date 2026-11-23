# Research report: learned dynamics and MPC on pendulum

## Abstract
We compared random-shooting MPC using nominal dynamics, learned one-step and five-step neural dynamics, and an ensemble under a small three-seed CPU budget. In this run nominal MPC substantially outperformed learned-model MPC. Five-step training did not improve closed-loop return over one-step training. Model rollout RMSE increased through 20 steps and then showed a lower 40-step value, reflecting the limitations of a single aggregate RMSE and available held-out trajectory windows. These findings are preliminary and specific to this simulator and budget.

## Introduction
Learned dynamics can support data-driven planning but introduce model error that planning may amplify. The benchmark asks when those models help relative to known analytical dynamics, measuring prediction separately from closed-loop control and compute.

## Research questions and hypotheses
H1 predicted multi-step training would reduce long-horizon error and could improve learned MPC. A failure hypothesis predicted planner performance would deteriorate from exploiting inaccurate models. These hypotheses were set before interpreting the benchmark outputs, though the initial design remains exploratory.

## Methodology
A custom Pendulum-compatible simulator uses internal angle/angular velocity state with wrapped angle errors. Dataset transitions were divided by episode into train/validation/test partitions. MLPs have two 64-unit SiLU layers. MPC uses random shooting, upright-angle/speed/torque cost, horizon 10 and 64 candidates. Three training seeds (11, 22, 33) used 5,000 transitions, 300 training steps, and three shared evaluation initial states per seed. Ensemble size was three. OOD nominal evaluations varied mass scale across 0.75, 1.0, 1.25, and 1.5. CPU timings and per-episode returns are in `results/benchmark.json`; plots are in `reports/figures/`.

## Experimental results
Across three seeds, average episode return was -162.19 for nominal MPC, -454.39 for one-step learned MPC, -525.82 for five-step learned MPC, -513.69 for ensemble mean MPC, and -511.25 for disagreement-penalized MPC. Less negative is better. The mass-shift nominal evaluations averaged -189.28 across nine shifted-seed cases; this pooled figure is descriptive only and combines parameter settings. See `results/benchmark.json` for seed-level values and measured planning latency.

One-step held-out model rollout RMSE was 1.35 at step 1, 2.22 at step 5, 3.61 at step 10, 4.83 at step 20, and 2.23 at step 40, aggregated over 644 starting windows. The non-monotonic 40-step metric is an aggregation artifact of endpoint errors and wrapped angle; inspect per-step curves before drawing compounding-error conclusions. The evidence does not support H1 in this setup.

## Failure analysis
The striking failure is poor learned MPC return despite supervised model training, consistent with planning sensitivity to learned model errors. The present benchmark does not yet isolate planner exploitation causally: horizon was not swept, and predicted selected trajectories were not compared with their simulator outcomes. Thus this is an observed performance gap, not proof of exploitation.

## Ablations and robustness
One-step versus five-step training favored one-step on return in this run. The nominal mass sweep shows parameter shift costs but requires matched per-parameter baseline curves for interpretation. Candidate count, horizon, data size, network capacity, uncertainty penalty, and gravity/damping/torque shifts remain pending.

## Discussion
For this small CPU budget, analytical dynamics were the strongest choice. Neural models and ensembles incurred markedly worse returns. Ensemble disagreement penalty made little difference relative to ensemble mean. Prediction metrics alone are insufficient to establish useful control models.

## Limitations
Only three training seeds and three evaluation starts per seed were used. The simulator is custom and not bitwise identical to Gymnasium. SAC was not run or matched. No formal confidence intervals, peak memory, optimizer resume, or controlled horizon-exploitation experiment is provided. Multi-step RMSE aggregation needs revision. Results should be treated as a portfolio smoke benchmark, not broad evidence.

## Conclusion
In the measured setup, learned dynamics did not improve MPC; nominal MPC performed better and more cheaply. Multi-step training and simple disagreement penalties did not rescue control. Larger, better controlled studies are needed before generalizing.
