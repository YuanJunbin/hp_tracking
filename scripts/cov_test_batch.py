import numpy as np
import argparse
import multiprocessing as mp
from functools import partial
from pathlib import Path

from cov_test_run import run_coverage_test
import pandas as pd
from tqdm import tqdm

DEFAULT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CASE_DIR = DEFAULT_ROOT / "case_config" / "generated_cases" / "1_targets"
DEFAULT_OUTPUT_DIR = DEFAULT_ROOT / "results" / "coverage"


def create_batches_for_predep(pre_dep_time, test_indices, batch_size):
    test_cases = [(index, pre_dep_time) for index in test_indices]

    batches = []
    for i in range(0, len(test_cases), batch_size):
        batch = test_cases[i:i + batch_size]
        batches.append(batch)
    
    return batches


def run_task(batch, case_dir, num_sim_runs):
    results = []
    
    for run_index, pre_dep_time in batch:
        case_path = Path(case_dir) / f"test_case_{run_index}.yaml"
        catch_prob, expected_time, empirical_prob, mean_cov_time = run_coverage_test(
            run_index,
            pre_dep_time,
            num_sim_runs=num_sim_runs,
            case_path=case_path,
        )
        results.append([run_index, pre_dep_time, catch_prob, expected_time, empirical_prob, mean_cov_time])
    
    return results


def process_predep_time(pre_dep_time, test_indices, batch_size, num_cores, output_dir, case_dir, num_sim_runs):
    print(f"Starting batch testing for Pre_Dep_Time = {pre_dep_time}...")

    test_batches = create_batches_for_predep(pre_dep_time, test_indices, batch_size)
    worker = partial(run_task, case_dir=case_dir, num_sim_runs=num_sim_runs)

    with mp.Pool(processes=num_cores) as pool:
        all_results = list(
            tqdm(
                pool.imap_unordered(worker, test_batches),
                total=len(test_batches),
                desc=f"Processing Pre_Dep_Time {pre_dep_time}",
            )
        )

    all_results_flat = [item for batch in all_results for item in batch]

    df = pd.DataFrame(all_results_flat, columns=["Test_Index", "Pre_Dep_Time", "Est_Catch_Prob", "Est_Exp_Time", "Empirical_Prob", "Empirical_Mean_Time"])

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = output_dir / f"coverage_results_predep_{pre_dep_time}.csv"
    df.to_csv(filename, index=False)

    print(f"Finished Pre_Dep_Time = {pre_dep_time}. Results saved to '{filename}'.")


def main():
    parser = argparse.ArgumentParser(description="Run batched coverage-estimator validation jobs.")
    parser.add_argument("--case-dir", type=str, default=str(DEFAULT_CASE_DIR), help="Directory containing 1-target test_case_*.yaml files.")
    parser.add_argument("--pre-dep-times", type=float, nargs="+", default=[0, 100, 200], help="List of pre-departure times to evaluate.")
    parser.add_argument("--batch-size", type=int, default=10, help="Number of cases per multiprocessing task.")
    parser.add_argument("--num-cores", type=int, default=max(1, mp.cpu_count() - 1), help="Number of worker processes.")
    parser.add_argument("--num-sim-runs", type=int, default=10000, help="Number of Monte Carlo runs per case.")
    parser.add_argument("--start-index", type=int, default=None, help="Optional first case index.")
    parser.add_argument("--end-index", type=int, default=None, help="Optional last case index, inclusive.")
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR), help="Directory to write CSV outputs.")
    args = parser.parse_args()

    case_dir = Path(args.case_dir).expanduser().resolve()
    case_files = sorted(case_dir.glob("test_case_*.yaml"))
    if not case_files:
        raise FileNotFoundError(f"No case files found in {case_dir}")

    test_indices = []
    for case_file in case_files:
        try:
            idx = int(case_file.stem.split("_")[-1])
        except ValueError:
            continue
        if args.start_index is not None and idx < args.start_index:
            continue
        if args.end_index is not None and idx > args.end_index:
            continue
        test_indices.append(idx)

    if not test_indices:
        raise ValueError("No matching case indices found for the requested range.")

    for pre_dep_time in args.pre_dep_times:
        process_predep_time(
            pre_dep_time=pre_dep_time,
            test_indices=test_indices,
            batch_size=args.batch_size,
            num_cores=args.num_cores,
            output_dir=args.output_dir,
            case_dir=case_dir,
            num_sim_runs=args.num_sim_runs,
        )

    print("All batch testing complete!")


if __name__ == "__main__":
    main()
