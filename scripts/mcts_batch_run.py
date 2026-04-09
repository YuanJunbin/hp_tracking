import argparse
import csv
from pathlib import Path
from typing import Optional, Union

from auto_full_run_demo_vis import run_mcts_simulation

DEFAULT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CASE_DIR = DEFAULT_ROOT / "case_config" / "generated_cases" / "6_targets"
DEFAULT_OUTPUT_DIR = DEFAULT_ROOT / "results" / "mcts"


def discover_case_files(case_dir: Path, start_index: Optional[int] = None, end_index: Optional[int] = None):
    case_files = []
    unsorted_case_files = []
    for case_file in case_dir.glob("test_case_*.yaml"):
        try:
            run_index = int(case_file.stem.split("_")[-1])
        except ValueError:
            continue
        unsorted_case_files.append((run_index, case_file))

    for run_index, case_file in sorted(unsorted_case_files, key=lambda item: item[0]):
        if start_index is not None and run_index < start_index:
            continue
        if end_index is not None and run_index > end_index:
            continue
        case_files.append((run_index, case_file))
    return case_files


def run_batch(
    case_dir: Union[str, Path],
    num_targets: int,
    exploration_c: float,
    output_csv: Union[str, Path],
    start_index=None,
    end_index=None,
):
    case_dir = Path(case_dir).expanduser().resolve()
    output_csv = Path(output_csv).expanduser().resolve()
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    case_files = discover_case_files(case_dir, start_index=start_index, end_index=end_index)
    if not case_files:
        raise FileNotFoundError(f"No matching case files found in {case_dir}")

    with output_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["Run Index", "History", "Final Uncertainty"])

        for run_index, case_path in case_files:
            print(f"Running MCTS case {run_index} from {case_path.name}")
            history, final_uncertainty = run_mcts_simulation(
                num_targets=num_targets,
                random_seed=run_index,
                run_index=run_index,
                exploration_c=exploration_c,
                case_path=case_path,
                debug_vis=False,
                record_frames=False,
            )
            writer.writerow([run_index, history, final_uncertainty])

    print(f"Saved MCTS batch results to {output_csv}")


def main():
    parser = argparse.ArgumentParser(description="Run batched pure-MCTS multi-target tracking cases.")
    parser.add_argument("--case-dir", type=str, default=str(DEFAULT_CASE_DIR), help="Directory containing test_case_*.yaml files.")
    parser.add_argument("--num-targets", type=int, default=6, help="Number of targets used by the selected case directory.")
    parser.add_argument("--exploration-c", type=float, default=6.0, help="MCTS exploration constant.")
    parser.add_argument("--start-index", type=int, default=None, help="Optional first case index.")
    parser.add_argument("--end-index", type=int, default=None, help="Optional last case index, inclusive.")
    parser.add_argument("--output-csv", type=str, default=None, help="CSV output path. Defaults to hp_tracking/results/mcts/...")
    args = parser.parse_args()

    output_csv = args.output_csv
    if output_csv is None:
        output_csv = DEFAULT_OUTPUT_DIR / f"mcts_results_targets_{args.num_targets}_C_{args.exploration_c}.csv"

    run_batch(
        case_dir=args.case_dir,
        num_targets=args.num_targets,
        exploration_c=args.exploration_c,
        output_csv=output_csv,
        start_index=args.start_index,
        end_index=args.end_index,
    )


if __name__ == "__main__":
    main()
