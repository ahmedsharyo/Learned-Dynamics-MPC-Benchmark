# Learned Dynamics MPC Benchmark

A Python benchmark for system identification and compute-aware control on Pendulum. It compares nominal-model MPC, one-step and multi-step learned MPC, ensemble mean and disagreement-penalized MPC. Optional SB3 SAC entry point is included.

## Architecture and plan

Environment/state handling, trajectory datasets, neural models/training, controllers, held-out prediction evaluation, experiment scripts, tests, and report are separated into `src/src.mbrl_benchmark/`. Phase 1 provides a compatible parameterized pendulum simulator and episode-level splits. Phase 2 implements one-step and contiguous multi-step losses. Phase 3 provides matched random-shooting MPC. Phase 4 scripts ensemble comparisons and optional SAC. Phase 5 provides configurable multi-seed runs and pending failure/ablation analyses.

## Install and run

Python 3.11+ is required. `python -m venv .venv && . .venv/bin/activate && pip install -e '.[test,research]'`

- `python scripts/run_smoke.py` quick end-to-end check
- `python scripts/collect_data.py --transitions 5000`
- `python scripts/train_dynamics.py --rollout 5 --device mps`
- `python scripts/run_benchmark.py` multi-seed main comparison
- `python scripts/train_sac.py --steps 50000`

Use `configs/smoke.yaml` and `configs/research.yaml` to adjust budgets. Results/checkpoints are written beneath `results/`. Seeds, configs, interactions, training time and online MPC latency are recorded. MPS falls back to CPU if unavailable; CUDA is not required. For reproducibility, preserve config and dataset artifacts. Checkpoint saving exists; optimizer-state resume remains unimplemented.

## Scientific scope

The benchmark simulator is an explicit, Gymnasium-style approximation; the optional SAC script uses Gymnasium's Pendulum-v1 and therefore is not yet strictly reward/environment matched to the custom MPC simulator. Do not treat these as a controlled SAC comparison without aligning implementations. The research run may be computationally expensive. The current run script measures core controller/prediction comparisons but does not yet produce all requested plots, OOD parameter curves, or a controlled planner-exploitation analysis. Report only executed outputs; no measurements are included in source documentation.
