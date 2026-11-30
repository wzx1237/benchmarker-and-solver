"""Run `python -m experiment1 --help` for the staged GPU workflow."""
import argparse
import fcntl
import json
from pathlib import Path

from .config import DEFAULTS, validate
from .core import ARMS, read_jsonl, write_json, write_jsonl
from .pipeline import Experiment
from .reference import FixtureModel, reference_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="runs/pilot", help="Immutable run directory")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("config", help="Write default config.json to stdout")
    ref = sub.add_parser("make-reference", help="Create explicitly procedural reference data")
    ref.add_argument("--output", required=True)
    ref.add_argument("--count", type=int, default=1000)
    ref.add_argument("--seed", type=int, default=1729)
    prepare = sub.add_parser("prepare", help="Verify real/reference JSONL and freeze splits")
    prepare.add_argument("--data", required=True)
    prepare.add_argument("--config", help="JSON overrides of defaults, frozen at first use")
    sub.add_parser("generate", help="Generate and exactly verify frozen benchmarker candidates")
    sub.add_parser("export-judge", help="Export separate frozen V/L questions for Jev")
    judge = sub.add_parser("import-judge", help="Validate and freeze actual Jev response JSONL")
    judge.add_argument("--responses", required=True)
    sub.add_parser("score", help="Estimate base solver pass rate with k samples per candidate")
    sub.add_parser("select", help="Freeze matched data for all arms and seeds")
    train = sub.add_parser("train", help="LoRA/QLoRA fine-tune each arm from the same base")
    train.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    evaluate = sub.add_parser("evaluate", help="Evaluate B0 and saved adapters")
    evaluate.add_argument("--arms", nargs="+", choices=("B0",) + ARMS, default=["B0", *ARMS])
    analyze = sub.add_parser("analyze", help="Aggregate accuracy, paired CIs, quality, budgets")
    analyze.add_argument("--arms", nargs="+", choices=("B0",) + ARMS, default=["B0", *ARMS])
    audit_parser = sub.add_parser("audit", help="Calibrate judge on independent positive/negative audit labels")
    audit_parser.add_argument("--labels", required=True)
    sub.add_parser("demo", help="CPU fixture of data stages, no model training or research results")
    args = parser.parse_args()
    if args.command == "config":
        print(json.dumps(DEFAULTS, indent=2))
        return
    if args.command == "make-reference":
        output = Path(args.output)
        if output.exists():
            raise ValueError("Reference output already exists")
        write_jsonl(output, reference_data(args.count, args.seed))
        print(f"Created {args.count} constructed reference examples at {output}")
        return
    root = Path(args.run)
    root.mkdir(parents=True, exist_ok=True)
    # Prevent concurrent stages from racing or overwriting checkpoints in one run.
    with (root / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another process owns this run directory") from error
        config = None
        if args.command == "prepare" and args.config:
            config = {**DEFAULTS, **json.loads(Path(args.config).read_text())}
        if args.command == "demo":
            config = {**DEFAULTS, "candidate_count": 40, "max_generation_attempts": 200,
                      "total_examples": 100, "training_seeds": [42], "diagnostic_examples": 8}
        if config:
            validate(config)
        experiment = Experiment(root, config)
        if args.command == "prepare":
            result = experiment.data(read_jsonl(args.data))
            print({name: len(rows) for name, rows in result["splits"].items()})
        elif args.command == "generate":
            print(f"Accepted {len(experiment.generate()['accepted'])} candidates")
        elif args.command == "export-judge":
            experiment.export_judge()
            print(root / "judge_requests.jsonl")
        elif args.command == "import-judge":
            experiment.import_judge(read_jsonl(args.responses))
        elif args.command == "score":
            experiment.score()
        elif args.command == "select":
            experiment.select()
        elif args.command == "train":
            experiment.train(args.arms)
        elif args.command == "evaluate":
            experiment.evaluate(args.arms)
        elif args.command == "analyze":
            report = experiment.analyze(args.arms)
            print(json.dumps(report["across_seeds"], indent=2))
        elif args.command == "audit":
            from .audit import audit
            result = audit(read_jsonl(args.labels))
            write_json(root / "judge_audit.json", result)
            print(json.dumps(result, indent=2))
        elif args.command == "demo":
            experiment.data(reference_data(300))
            candidates = experiment.generate(FixtureModel())
            requests = experiment.export_judge()
            experiment.import_judge([{**row, "model": "DEMO_FIXTURE_NOT_JEV", "revision": "fixture-v1",
                                      "validity": 1.0, "learnability_level": 3, "confidence": 1.0}
                                     for row in requests])
            experiment.score(FixtureModel())
            selection = experiment.select()
            # Exercise evaluation and analysis with B0 only. No adapters or training are fabricated.
            experiment.evaluate(("B0",), FixtureModel)
            report = experiment.analyze(("B0",))
            write_json(root / "DEMO_ONLY.json", {"model_training": "not run", "judge": "fixture, not Jev",
                       "research_results": False, "candidate_count": len(candidates["accepted"]),
                       "arms_selected": list(selection["42"])})
            print(f"CPU fixture passed. No training performed. Artifacts: {root}")


if __name__ == "__main__":
    main()
