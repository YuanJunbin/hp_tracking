---
venue: RAL
year: 2025
repo: yuanjunbin__hp_tracking
url: https://github.com/yuanjunbin/hp_tracking
commit: d64c5b0
paper: Hierarchical Planning for Long-Horizon Multi-Target Tracking Under Target Motion Uncertainty
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, docker/demo/run_demo.py
base_image: python:3.11-slim-bookworm
gpu_required: "no"
data: synthetic
demo: seeded case generation; coverage estimator vs 1000-run Monte Carlo on 3 one-target cases; one full 900 s 6-target MCTS tracking mission vs no-observation baseline; optional GIF
run_command: docker build -t osrr/yuanjunbin__hp_tracking:demo . && docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void osrr/yuanjunbin__hp_tracking:demo
result: partial
result_detail: "coverage estimator vs Monte Carlo catch prob 0.987/0.989, 0.950/0.925, 0.992/0.946; 6-target MCTS mission U 121.68 (run 1) / 110.08 (run 2) vs 153.98 without observations, 6/6 and 10/12 searches found; GIF rendered; RESULT: PASS twice"
fixes: none needed in upstream code; added Dockerfile with pinned deps and MPLBACKEND=Agg; demo seeds Python random before calling generate_cases (no seed option upstream)
image_size: 530 MB
build_minutes: 0.5
work_minutes: 45
date: "2026-12-13"
---

## Summary

hp_tracking is the pure-Python release of the paper's hierarchical planner: an MCTS task planner picks which
uncertain target to search for next, with found and lost branches. A shifting-spiral coverage planner flies over the
target's Kalman-filter belief, and an analytic coverage estimator supplies catch probabilities and find times to the
MCTS. It has no ROS, no learned parts and no dataset: test cases are generated at random. I added a slim Python
Docker image and a headless demo built from the README's own entry points (`generate_cases.py`, `cov_test_run.py`,
`auto_full_run_demo_vis.py`, `render_recording.py`). It ran end to end and printed `[demo] RESULT: PASS`.

## Repository

- `case_config/generate_cases.py`: makes YAML cases (hetero/homo profiles; drone speed 30, budget 900 s, sensor
  width 100, MCTS planning time 30 s).
- `scripts/`: `mcts_mdp.py` (MCTS, bounded by wall-clock time), `coverage.py` (analytic estimator),
  `spiral_planner.py`, KF belief/target/environment simulation, `cov_test_run/batch.py` (estimator vs Monte Carlo
  validation), `auto_full_run_demo_vis.py` and `mcts_batch_run(_parallel).py` (missions), `render_recording.py`
  (GIF/MP4), `tree_vis.py` (graphviz).
- Python 19 files, about 3.5k lines. Dependencies: numpy, scipy, matplotlib, pyyaml, pandas, tqdm, graphviz, psutil
  (no requirements file).

## Steps

1. Read README and scripts. Every script imports its siblings by bare module name, so they must run from
   `scripts/` or have it on `sys.path`. The case generator has no seed option. MCTS search runs for `planning_time`
   seconds of wall-clock time (30 s for the first plan, then min(30 s, execution time) for each replan while flying).
2. Wrote `Dockerfile` (`python:3.11-slim-bookworm`; pins numpy 1.26.4, scipy 1.13.1, matplotlib 3.9.2, pandas 2.2.3,
   pyyaml 6.0.2, tqdm 4.66.5, graphviz 0.20.3, psutil 6.0.0; `MPLBACKEND=Agg`; non-root user `hp`). The build took
   26 s (pip wheels only, nothing compiled, so the 3-job build limit did not come into play).
3. Wrote `docker/demo/run_demo.py`. It seeds `random`/`numpy` and calls `generate_cases.generate_multiple_test_cases`
   for 3 one-target cases and 1 six-target case, all hetero. It runs `run_coverage_test` (30 s pre-departure, 1000
   Monte Carlo runs) and requires |estimated - empirical| catch probability <= 0.1. It then runs one
   `run_mcts_simulation` with exploration c = 600 (the README value) and requires at least one target found and a
   final U below the no-observation U (every belief propagated over the 900 s budget without updates). With
   `DEMO_RENDER=1` it also renders every 20th frame of the recording to a GIF. Outputs go to `DEMO_OUTPUT_DIR` or a
   `tempfile` directory. No exec/eval, and pyflakes reports nothing.
4. Run 1 (`--cpus=3 -e NVIDIA_VISIBLE_DEVICES=void -e DEMO_RENDER=1`) passed. The mission took 197 s of wall-clock
   time; the whole run took about 4.5 min.
5. Run 2: rebuilt (only a `# nosec` comment had changed), ran as the host uid with `DEMO_OUTPUT_DIR` mounted, and
   checked that the cases, the recording pickle (61 MB) and the GIF (1.9 MB, 91 frames) are written to the volume
   with the host's ownership. The coverage numbers were identical to run 1 (they are seeded). The MCTS mission
   differed because the search is bounded by wall-clock time: 13 decisions in 343 s, final U 110.08, PASS.

All containers ran with `--cpus=3` and `-e NVIDIA_VISIBLE_DEVICES=void` (CPU only). No neural networks are
involved. No ROS, so ROS_DOMAIN_ID was not needed.

## Result

```
[demo] generated 3 1-target cases and 1 6-target case (seed 0)
[demo] coverage validation: pre-departure 30.0 s, 1000 Monte Carlo runs per case
[demo] coverage case 0: est_catch_prob=0.987 emp_catch_prob=0.989 |diff|=0.002 est_find_time=26.7s emp_mean_time=26.3s (6s) OK
[demo] coverage case 1: est_catch_prob=0.950 emp_catch_prob=0.925 |diff|=0.025 est_find_time=58.3s emp_mean_time=57.0s (10s) OK
[demo] coverage case 2: est_catch_prob=0.992 emp_catch_prob=0.946 |diff|=0.046 est_find_time=13.9s emp_mean_time=12.8s (5s) OK
[demo] MCTS tracking: 6 targets, exploration_c=600.0, case test_case_0.yaml
[demo] MCTS mission (197s wall): history=[(4, True), (3, True), (2, True), (6, True), (2, True), (4, True), (4, 'keep')]
[demo] MCTS mission: searches=7 found=6 lost=0 final_U=121.68 no_observation_U=153.98 reduction=32.30 OK
[demo] rendered 91 frames to /tmp/hp_tracking_demo_7ri_3mp4/recordings/mcts_0.gif
[demo] RESULT: PASS
```

Run 2 (same seed, `--user` and an output volume; the wall-clock-bounded MCTS made different decisions):

```
[demo] MCTS mission (343s wall): history=[(4, True), (2, True), (4, True), (6, True), (5, True), (6, True), (3, False), (1, False), (6, True), (5, True), (6, True), (5, True), (5, 'keep')]
[demo] MCTS mission: searches=13 found=10 lost=2 final_U=110.08 no_observation_U=153.98 reduction=43.90 OK
[demo] rendered 91 frames to /out/recordings/mcts_0.gif
[demo] RESULT: PASS
```

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/yuanjunbin__hp_tracking.git
cd yuanjunbin__hp_tracking
docker build -t hp_tracking:demo .
docker run --rm hp_tracking:demo
# keep outputs (cases, recording pickle, GIF):
mkdir -p out && docker run --rm -e DEMO_RENDER=1 -e DEMO_OUTPUT_DIR=/out -v "$PWD/out:/out" \
  --user "$(id -u):$(id -g)" hp_tracking:demo
# other knobs: -e DEMO_SEED=N -e DEMO_COV_CASES=N -e DEMO_SIM_RUNS=N -e DEMO_NUM_TARGETS=N
#              -e DEMO_EXPLORATION_C=600 -e DEMO_PLANNING_TIME=30
```

On a host whose default Docker runtime is nvidia, add `-e NVIDIA_VISIBLE_DEVICES=void`; no GPU is used.

## Limitations / notes

- The paper's experiments (100 cases per setting, baseline planners, the full statistical comparison) are not
  reproduced. The release contains only the MCTS planner, and the demo runs one mission plus three coverage cases.
  `mcts_batch_run(_parallel).py` and `cov_test_batch.py` are in the image for the full batches.
- MCTS search is bounded by wall-clock time, so mission decisions depend on CPU speed and load. Runs are not
  bit-for-bit reproducible even with fixed seeds, although case generation and observation noise are seeded.
- The no-observation comparison is a sanity baseline, not one of the paper's baselines.
- In run 1 the planner searched for 4 of the 6 targets, then kept tracking target 4. In run 2 it reached all 6 and
  lost targets 3 and 1. Final U was 121.68 in run 1 and 110.08 in run 2: the outcome depends on timing.
- `--debug-vis` modes (interactive matplotlib plus `input()`) and the graphviz tree view need a display or the
  graphviz binary, which is not installed. They are not exercised here.

## Reviewer note (2026-12-13)

Downgraded from success to partial. The code runs end to end and its parts are consistent: the coverage estimator agrees with Monte Carlo, and the planner beats a no-observation baseline. But none of the paper's experiments were run (100 cases per setting against the baseline planners), so no number was compared with the paper. The 0.992 vs 0.946 estimator/Monte Carlo gap in the third case is also larger than the others.
