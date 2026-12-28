import argparse

from .common import load_grouped_csv
from .config import ExperimentConfig, create_run_dir, initialize_records, write_artefact_index
from .llm import ChatClient
from .schemas import TraceWriter
from .translation.cli import register_commands
from .workflow import run_agent, write_outputs


def run_command(args):
    config = ExperimentConfig.from_file(args.config)
    seed_groups = load_grouped_csv(config.seed_corpus, "target_topic")
    run_dir = create_run_dir(args.output_dir)
    initialize_records(config, run_dir)
    trace = TraceWriter(run_dir / "records.jsonl")
    client = ChatClient.from_mapping(config.model)
    rows = run_agent(config, run_dir, trace, seed_groups, client)
    result = write_outputs(run_dir, rows, planned=config.auto_plan_scenarios)
    write_artefact_index(config, run_dir, result)
    print(f"c: {result['generated_rows']} generated rows, {result['final_rows']} final rows")
    print(run_dir)


def main():
    parser = argparse.ArgumentParser(description="Run the Cantonese corpus agent workflow.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser("run", help="run the corpus agent")
    run_parser.add_argument("--config", required=True, help="experiment JSON config")
    run_parser.add_argument("--output-dir", help="new run directory")
    run_parser.set_defaults(func=run_command)
    register_commands(subparsers)
    args = parser.parse_args()
    try:
        args.func(args)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Agent failed: {exc}\n")


if __name__ == "__main__":
    main()
