import os
import sys
import argparse

# Add parent directory to sys.path if not present to enable resolving local modules
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

from csv_analyst.pipeline import CSVAnalysisPipeline

def main():
    parser = argparse.ArgumentParser(description="Stateful CSV Analysis Engine CLI tool.")
    parser.add_argument("csv_path", help="Path to the CSV dataset file.")
    parser.add_argument(
        "--step", "-s",
        default="next",
        choices=["next", "profile", "clean", "outliers", "pca", "anomaly", "plan", "reset", "all"],
        help="Pipeline action/step to execute. Defaults to 'next' (auto-advance)."
    )
    parser.add_argument(
        "--params", "-p",
        default="",
        help="Optional custom parameters or planner prompts."
    )
    parser.add_argument(
        "--workspace", "-w",
        default=os.path.join(parent_dir, "workspace_files"),
        help="Directory to save reports and state tracking files."
    )

    args = parser.parse_args()

    if not os.path.exists(args.csv_path):
        print(f"Error: CSV file not found at '{args.csv_path}'")
        sys.exit(1)

    try:
        pipeline = CSVAnalysisPipeline(csv_path=args.csv_path, workspace_dir=args.workspace)
        result = pipeline.run_step(action=args.step, custom_parameters=args.params)
        print("\n" + result)
    except Exception as e:
        print(f"Execution Error: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
