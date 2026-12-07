from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import yaml

from .data import inspect_glaucoma, load_glaucoma_records, read_split, write_splits
from .evaluation import (
    evaluate_predictions,
    parse_prediction,
    predictions_from_function,
    rule_based_extract,
)
from .model import generate, load_adapter, train_lora
from .prompting import load_system_prompt
from .tracking import Tracker


def load_config(path: str) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def cmd_data_audit(args) -> int:
    config = load_config(args.config)
    report = inspect_glaucoma(config["paths"]["raw_source"])
    out = Path("reports")
    out.mkdir(exist_ok=True)
    (out / "glaucoma_inspection.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


def cmd_prepare_data(args) -> int:
    config = load_config(args.config)
    records, report = load_glaucoma_records(config["paths"]["raw_source"])
    counts = write_splits(records, config["paths"]["processed"], seed=config["seed"])
    manifest = {
        "source": "glaucoma",
        "source_url": "https://github.com/jche253/Glaucoma_Med_Dataset",
        "source_license": "BSD-3-Clause (as distributed by the source repository)",
        "source_commit": "15e67ea86ed0678425ec0948032f3fe9f77f30db",
        "task_profile": config["task_profile"],
        "seed": config["seed"],
        "conversion_policy": "unique normalized note match; omit multi-drug rows because source has no relation IDs; map DOSAGE/STRENGTH to dose",
        "source_report": report,
        "split_counts": counts,
    }
    manifest_path = Path(config["paths"]["manifest"])
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


def cmd_rule_eval(args) -> int:
    config = load_config(args.config)
    records = read_split(Path(config["paths"]["processed"]) / f"glaucoma_{args.split}.jsonl")
    train_records = read_split(Path(config["paths"]["processed"]) / "glaucoma_train.jsonl")
    vocab = sorted({item.name for record in train_records for item in record.gold.medications})
    predictions = predictions_from_function(records, lambda text: rule_based_extract(text, vocab))
    metrics = evaluate_predictions(records, predictions)
    metrics["vocabulary_source"] = "glaucoma_train"
    metrics["vocabulary_size"] = len(vocab)
    out = Path(config["paths"]["reports"]) / f"rule_based_{args.split}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return 0


def _run_dir(config: dict, label: str) -> Path:
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    path = Path(config["paths"].get("artifacts", "artifacts")) / label / run_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def _records_for_split(config: dict, split: str):
    return read_split(Path(config["paths"]["processed"]) / f"glaucoma_{split}.jsonl")


def cmd_train(args) -> int:
    config = load_config(args.config)
    if args.max_examples:
        config["training"]["example_limit"] = args.max_examples
    if args.max_steps:
        config["training"]["max_steps"] = args.max_steps
    records = _records_for_split(config, "train")
    system_prompt = load_system_prompt(args.prompt)
    run_dir = _run_dir(config, "runs")
    tracker = Tracker(run_dir)
    tracker.param("split", "train")
    tracker.param("smoke", args.smoke)
    tracker.param("requested_model", config["model"]["primary_id"])
    try:
        report = train_lora(
            records,
            config,
            run_dir / "adapter",
            system_prompt,
            force_fallback=args.force_fallback,
            smoke=args.smoke,
        )
        for key in ("steps", "examples", "trainable_parameters", "total_parameters", "elapsed_seconds"):
            tracker.metric(f"training_{key}", float(report[key]))
        tracker.tag("status", "completed")
        tracker.artifact(run_dir / "adapter" / "training_report.json")
        tracking = tracker.close()
        result = {"run_dir": str(run_dir), "adapter_dir": str(run_dir / "adapter"), "training": report, "tracking": tracking}
        (run_dir / "run_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result, indent=2))
        return 0
    except Exception as exc:
        tracker.tag("status", "failed")
        tracker.tag("error", str(exc))
        tracker.close()
        raise


def cmd_model_eval(args) -> int:
    config = load_config(args.config)
    records = _records_for_split(config, args.split)
    if args.limit:
        records = records[: args.limit]
    system_prompt = load_system_prompt(args.prompt)
    bundle = load_adapter(args.adapter, config)
    predictions = []
    for record in records:
        raw = generate(bundle, record.text, system_prompt, max_new_tokens=args.max_new_tokens or int(config["model"]["max_new_tokens"]))
        predictions.append(parse_prediction(record.record_id, record.text, raw))
    metrics = evaluate_predictions(records, predictions)
    metrics.update({"split": args.split, "limit": args.limit, "adapter": str(args.adapter), "model_id": bundle.model_id})
    report_dir = Path(config["paths"].get("reports", "reports"))
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"model_{args.split}.json"
    report_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    if args.predictions:
        prediction_path = Path(args.predictions)
        prediction_path.parent.mkdir(parents=True, exist_ok=True)
        prediction_path.write_text(
            "\n".join(
                json.dumps({"record_id": prediction.record_id, "raw_text": prediction.raw_text, "schema_error": prediction.schema_error, "grounding_errors": prediction.grounding_errors})
                for prediction in predictions
            )
            + "\n",
            encoding="utf-8",
        )
    print(json.dumps(metrics, indent=2))
    return 0


def cmd_serve(args) -> int:
    import uvicorn

    from .api import InferenceEngine, create_app

    config = load_config(args.config)
    system_prompt = load_system_prompt(args.prompt)
    bundle = load_adapter(args.adapter, config)

    def extractor(note: str):
        from .schema import parse_extraction

        raw = generate(bundle, note, system_prompt, max_new_tokens=int(config["model"]["max_new_tokens"]))
        return parse_extraction(raw)

    app = create_app(InferenceEngine(extractor, model_id=bundle.model_id, adapter_id=str(args.adapter)))
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Clinical medication extraction MVP")
    parser.add_argument("--config", default="configs/default.yaml")
    sub = parser.add_subparsers(dest="command", required=True)
    audit = sub.add_parser("data-audit")
    audit.set_defaults(func=cmd_data_audit)
    prepare = sub.add_parser("prepare-data")
    prepare.set_defaults(func=cmd_prepare_data)
    evaluate = sub.add_parser("evaluate-rule")
    evaluate.add_argument("--split", default="validation", choices=["train", "validation", "test"])
    evaluate.set_defaults(func=cmd_rule_eval)
    train = sub.add_parser("train")
    train.add_argument("--prompt", default="prompts/extraction_v1.txt")
    train.add_argument("--smoke", action="store_true", help="run the smallest real adapter update")
    train.add_argument("--force-fallback", action="store_true", help="use the configured small model even if CUDA is available")
    train.add_argument("--max-examples", type=int, help="bound training examples for a local feasibility run")
    train.add_argument("--max-steps", type=int, help="override configured optimization steps")
    train.set_defaults(func=cmd_train)
    model_eval = sub.add_parser("evaluate-model")
    model_eval.add_argument("--adapter", required=True)
    model_eval.add_argument("--prompt", default="prompts/extraction_v1.txt")
    model_eval.add_argument("--split", default="validation", choices=["train", "validation", "test"])
    model_eval.add_argument("--predictions")
    model_eval.add_argument("--limit", type=int, help="evaluate only the first N held-out records")
    model_eval.add_argument("--max-new-tokens", type=int, help="override the configured generation budget")
    model_eval.set_defaults(func=cmd_model_eval)
    serve = sub.add_parser("serve")
    serve.add_argument("--adapter", required=True)
    serve.add_argument("--prompt", default="prompts/extraction_v1.txt")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--log-level", default="info")
    serve.set_defaults(func=cmd_serve)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

