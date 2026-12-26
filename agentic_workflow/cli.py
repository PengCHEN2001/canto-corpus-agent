import argparse
import json
from pathlib import Path

from .common import load_grouped_csv
from .config import ExperimentConfig, create_run_dir, write_manifest
from .evaluation import evaluate_run
from .llm import ChatClient
from .schemas import TraceWriter, write_json
from .workflow import run_agent, run_direct, write_outputs


def run_command(args):
    config = ExperimentConfig.from_file(args.config)
    source_path = config.real_corpus if config.source_type == "real" else config.seed_corpus
    topic_column = "topic" if config.source_type == "real" else "target_topic"
    source_groups = load_grouped_csv(source_path, topic_column)
    run_dir = create_run_dir(args.output_dir)
    write_json(run_dir / "config.json", config.to_dict())
    trace = TraceWriter(run_dir / "traces" / "run.jsonl")
    corpora = []
    for corpus_id, system_config in config.systems.items():
        if args.only and corpus_id != args.only:
            continue
        client = ChatClient.from_mapping(system_config)
        if system_config["system"] == "direct":
            rows = run_direct(
                config, corpus_id, system_config, run_dir, trace, source_groups, client,
            )
        elif system_config["system"] == "agent":
            rows = run_agent(
                config, corpus_id, system_config, run_dir, trace, source_groups, client,
            )
        else:
            raise ValueError(f"unknown system: {system_config['system']}")
        result = write_outputs(run_dir, corpus_id, rows)
        result["label"] = system_config.get("label", system_config["system"])
        corpora.append(result)
        print(f"{corpus_id}: {result['raw_rows']} raw rows, {result['final_rows']} final rows")
    write_manifest(config, run_dir, corpora)
    print(run_dir)


def evaluate_command(args):
    run_dir = Path(args.run_dir)
    config = ExperimentConfig.from_dict(
        json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    )
    summary = evaluate_run(run_dir, config)
    print(run_dir / "evaluations" / "summary.json")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Run and evaluate the Cantonese corpus agent workflow.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="run configured corpus systems")
    run_parser.add_argument("--config", required=True, help="experiment JSON config")
    run_parser.add_argument("--output-dir", help="new run directory")
    run_parser.add_argument("--only", choices=("a", "b", "c"), help="run only one corpus")
    run_parser.set_defaults(func=run_command)

    eval_parser = subparsers.add_parser("evaluate", help="judge and score a completed run")
    eval_parser.add_argument("--run-dir", required=True)
    eval_parser.set_defaults(func=evaluate_command)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
