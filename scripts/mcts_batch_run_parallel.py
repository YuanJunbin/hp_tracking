import argparse
import csv
import math
import os
import subprocess
import sys
from pathlib import Path

try:
    import psutil
except ImportError:  # pragma: no cover - optional dependency
    psutil = None

from mcts_batch_run import DEFAULT_CASE_DIR, DEFAULT_OUTPUT_DIR, discover_case_files

DEFAULT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TMP_DIR = DEFAULT_ROOT / "results" / "mcts_parallel" / "chunks"


def chunk_case_ranges(case_files, num_workers):
    if not case_files:
        return []

    num_workers = max(1, min(num_workers, len(case_files)))
    chunk_size = int(math.ceil(len(case_files) / num_workers))
    chunks = []
    for worker_id in range(num_workers):
        chunk = case_files[worker_id * chunk_size : (worker_id + 1) * chunk_size]
        if not chunk:
            continue
        start_index = chunk[0][0]
        end_index = chunk[-1][0]
        chunks.append((worker_id, start_index, end_index, len(chunk)))
    return chunks


def parse_cpu_ids(cpu_ids_arg, num_workers):
    if cpu_ids_arg:
        return [int(token.strip()) for token in cpu_ids_arg.split(",") if token.strip()]
    return None


def merge_chunk_csvs(chunk_csvs, output_csv):
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for chunk_csv in chunk_csvs:
        with chunk_csv.open("r", newline="", encoding="utf-8") as file:
            reader = csv.reader(file)
            header = next(reader, None)
            rows.extend(reader)

    rows.sort(key=lambda row: int(row[0]))

    with output_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["Run Index", "History", "Final Uncertainty"])
        writer.writerows(rows)


def run_parallel_batch(
    case_dir,
    num_targets,
    exploration_c,
    output_csv,
    num_workers,
    start_index=None,
    end_index=None,
    cpu_ids_arg=None,
):
    case_dir = Path(case_dir).expanduser().resolve()
    output_csv = Path(output_csv).expanduser().resolve()

    case_files = discover_case_files(case_dir, start_index=start_index, end_index=end_index)
    if not case_files:
        raise FileNotFoundError(f"No case files found in {case_dir}")

    chunks = chunk_case_ranges(case_files, num_workers)
    if not chunks:
        raise ValueError("No worker chunks were created.")

    cpu_ids = parse_cpu_ids(cpu_ids_arg, len(chunks))
    chunk_dir = DEFAULT_TMP_DIR
    chunk_dir.mkdir(parents=True, exist_ok=True)

    script_path = Path(__file__).resolve().with_name("mcts_batch_run.py")
    processes = []
    chunk_csvs = []

    for worker_id, start_index, end_index, chunk_len in chunks:
        chunk_csv = chunk_dir / f"mcts_chunk_{worker_id}_{start_index}_{end_index}.csv"
        if chunk_csv.exists():
            chunk_csv.unlink()
        chunk_csvs.append(chunk_csv)

        cmd = [
            sys.executable,
            str(script_path),
            "--case-dir",
            str(case_dir),
            "--num-targets",
            str(num_targets),
            "--exploration-c",
            str(exploration_c),
            "--start-index",
            str(start_index),
            "--end-index",
            str(end_index),
            "--output-csv",
            str(chunk_csv),
        ]

        process = subprocess.Popen(cmd)
        assigned_cpu = None
        if cpu_ids and psutil is not None:
            assigned_cpu = cpu_ids[worker_id % len(cpu_ids)]
            try:
                psutil.Process(process.pid).cpu_affinity([assigned_cpu])
            except Exception:
                assigned_cpu = None

        if assigned_cpu is None:
            print(f"Started worker {worker_id} (pid={process.pid}) for cases {start_index}-{end_index} ({chunk_len} cases)")
        else:
            print(
                f"Started worker {worker_id} (pid={process.pid}) on CPU {assigned_cpu} "
                f"for cases {start_index}-{end_index} ({chunk_len} cases)"
            )
        processes.append(process)

    failed = False
    for process in processes:
        return_code = process.wait()
        if return_code != 0:
            failed = True

    if failed:
        raise RuntimeError("At least one worker failed. Check the worker output above.")

    merge_chunk_csvs(chunk_csvs, output_csv)
    print(f"Merged parallel MCTS results to {output_csv}")


def main():
    parser = argparse.ArgumentParser(description="Run local parallel pure-MCTS multi-target tracking batches.")
    parser.add_argument("--case-dir", type=str, default=str(DEFAULT_CASE_DIR), help="Directory containing test_case_*.yaml files.")
    parser.add_argument("--num-targets", type=int, default=6, help="Number of targets used by the selected case directory.")
    parser.add_argument("--exploration-c", type=float, default=6.0, help="MCTS exploration constant.")
    parser.add_argument("--num-workers", type=int, default=os.cpu_count() or 4, help="Number of local worker processes.")
    parser.add_argument("--start-index", type=int, default=None, help="Optional first case index.")
    parser.add_argument("--end-index", type=int, default=None, help="Optional last case index, inclusive.")
    parser.add_argument("--cpu-ids", type=str, default=None, help="Optional comma-separated CPU ids for affinity assignment.")
    parser.add_argument("--output-csv", type=str, default=None, help="Merged CSV output path.")
    args = parser.parse_args()

    output_csv = args.output_csv
    if output_csv is None:
        output_csv = DEFAULT_OUTPUT_DIR / f"mcts_results_parallel_targets_{args.num_targets}_C_{args.exploration_c}.csv"

    run_parallel_batch(
        case_dir=args.case_dir,
        num_targets=args.num_targets,
        exploration_c=args.exploration_c,
        output_csv=output_csv,
        num_workers=args.num_workers,
        start_index=args.start_index,
        end_index=args.end_index,
        cpu_ids_arg=args.cpu_ids,
    )


if __name__ == "__main__":
    main()
