import argparse
import json
from pathlib import Path

from .config import ExperimentConfig
from .translation.cli import register_commands
from .workflow import run_agent


def run_command(args):
    payload = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("config must be a JSON object")
    if args.seeds_per_topic is not None:
        payload["seeds_per_topic"] = args.seeds_per_topic
    if "topic_targets" in payload and (args.topics is not None or args.target_pairs is not None):
        configured = dict(ExperimentConfig.from_dict(payload).topic_targets)
        targets = []
        for topic in args.topics or configured:
            target = args.target_pairs if args.target_pairs is not None else configured.get(topic)
            if target is None:
                raise ValueError(f"No target_pairs configured for {topic!r}. Supply --target-pairs or add a topic_targets entry.")
            targets.append({"topic": topic, "target_pairs": target})
        payload["topic_targets"] = targets
    else:
        for key in ("topics", "target_pairs"):
            value = getattr(args, key, None)
            if value is not None:
                payload[key] = value
    summary = run_agent(payload, output_dir=args.output_dir)
    print(f"{summary['status']}: {summary['exported_pairs']}/{summary['requested_pairs']} pairs "
          f"({summary['final_deficit']} missing)")
    print(Path(summary["run_dir"]) / "summary.json")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Run the Cantonese corpus agent workflow.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser("run", help="run the corpus agent")
    run_parser.add_argument("--config", required=True, help="experiment JSON config")
    run_parser.add_argument("--output-dir", help="new run directory")
    run_parser.add_argument("--topics", nargs="+", help="override the requested topics")
    run_parser.add_argument("--seeds-per-topic", type=int, help="override the dynamic seed quota per topic")
    run_parser.add_argument("--target-pairs", type=int, help="override the desired pair count per topic")
    run_parser.set_defaults(func=run_command)
    register_commands(subparsers)
    args = parser.parse_args()
    try:
        result = args.func(args)
        if args.command == "run" and result["status"] == "failed":
            parser.exit(1)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Agent failed: {exc}\n")


if __name__ == "__main__":
    main()
