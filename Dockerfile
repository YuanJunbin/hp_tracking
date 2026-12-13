#### Headless CPU demo image for hp_tracking (RAL 2025, "Hierarchical Planning for Long-Horizon
#### Multi-Target Tracking Under Target Motion Uncertainty"). Pure Python, no ROS, no GPU.
####
#### Build (from the repository root):
####   docker build -t hp_tracking:demo .
####
#### Run the demo (seeded case generation, coverage-estimator vs Monte Carlo validation on 3
#### 1-target cases, then one full 900 s 6-target MCTS tracking mission; ~5-10 min on one core;
#### prints "[demo] RESULT: PASS|FAIL" and exits with 0|1):
####   docker run --rm hp_tracking:demo
#### Options (environment variables, see docker/demo/run_demo.py):
####   -e DEMO_SEED=0 -e DEMO_COV_CASES=3 -e DEMO_SIM_RUNS=1000 -e DEMO_PRE_DEP_TIME=30
####   -e DEMO_NUM_TARGETS=6 -e DEMO_EXPLORATION_C=600 -e DEMO_PLANNING_TIME=30 (MCTS wall-clock s)
####   -e DEMO_RENDER=1 (also writes a GIF of the mission)  -e DEMO_OUTPUT_DIR=/out (keep outputs)
####   docker run --rm -e DEMO_RENDER=1 -e DEMO_OUTPUT_DIR=/out -v "$PWD/out:/out" \
####     --user "$(id -u):$(id -g)" hp_tracking:demo
####
#### Upstream scripts work as documented in README.md, e.g.:
####   docker run --rm hp_tracking:demo bash -c "python case_config/generate_cases.py --num-targets 6 \
####     --num-cases 1 --output-dir /tmp/c && python scripts/auto_full_run_demo_vis.py \
####     --case-path /tmp/c/test_case_0.yaml --run-index 0 --exploration-c 600"
FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    PIP_NO_CACHE_DIR=1

RUN pip install \
        numpy==1.26.4 \
        scipy==1.13.1 \
        matplotlib==3.9.2 \
        pandas==2.2.3 \
        pyyaml==6.0.2 \
        tqdm==4.66.5 \
        graphviz==0.20.3 \
        psutil==6.0.0

RUN useradd --create-home --uid 1000 hp
WORKDIR /hp_tracking
COPY --chown=hp:hp . /hp_tracking

USER hp
CMD ["python", "docker/demo/run_demo.py"]
