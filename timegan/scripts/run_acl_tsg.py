"""Run the reproducible ACL-TSG TimeGAN generation and OHLCV repair pipeline.

Example:
    python scripts/run_acl_tsg.py --input-csv data/stock_data.csv --seed 42
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from acl_tsg.pipeline import ACLTSGConfig, run_acl_tsg  # noqa: E402
from acl_tsg.rules import Rule  # noqa: E402


def _load_rules(path: Path | None) -> tuple[Rule, ...]:
    if path is None:
        return ()
    payload = json.loads(path.read_text(encoding="utf-8"))
    entries = payload.get("rules", []) if isinstance(payload, dict) else payload
    if not isinstance(entries, list):
        raise ValueError("Rules JSON must be a list or an object with a 'rules' list.")
    rules = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Each rules JSON entry must be an object.")
        values = dict(entry)
        if values.get("operator") == "between" and isinstance(values.get("threshold"), list):
            values["threshold"] = tuple(values["threshold"])
        rules.append(Rule(**values))
    return tuple(rules)


def _parse_weight_candidates(value: str) -> tuple[float, ...]:
    if not value.strip():
        return ()
    try:
        return tuple(float(item.strip()) for item in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "Logical-loss weights must be comma-separated numbers, for example 0,0.1,1.0."
        ) from exc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", default="data/stock_data.csv", help="Numeric OHLCV CSV input.")
    parser.add_argument("--output-dir", help="New result directory; existing paths are refused.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sequence-length", type=int, default=24)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--validation-ratio", type=float, default=0.15)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--hidden-dim", type=int, default=8)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--torch-num-threads", type=int, default=1)
    parser.add_argument("--price-floor", type=float, default=1e-12)
    parser.add_argument("--cvar-alpha", type=float, default=0.95)
    parser.add_argument("--rules-json", type=Path, help="Optional user-configured soft-rule JSON.")
    parser.add_argument(
        "--logical-loss-weights",
        type=_parse_weight_candidates,
        default=(),
        help=(
            "Opt into validation-based fixed-weight selection; provide at least two comma-separated "
            "candidates including 0, for example 0,0.1,1.0."
        ),
    )
    parser.add_argument("--validation-logic-weight", type=float, default=1.0)
    parser.add_argument("--smooth-hinge-tau", type=float, default=0.1)
    args = parser.parse_args()

    input_path = Path(args.input_csv)
    if not input_path.is_absolute():
        input_path = PROJECT_ROOT / input_path
    if args.output_dir:
        output_dir = Path(args.output_dir)
        if not output_dir.is_absolute():
            output_dir = PROJECT_ROOT / output_dir
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        output_dir = PROJECT_ROOT / "results" / "acl_tsg_runs" / f"run_{stamp}"

    report = run_acl_tsg(
        ACLTSGConfig(
            csv_path=input_path,
            output_dir=output_dir,
            seed=args.seed,
            sequence_length=args.sequence_length,
            train_ratio=args.train_ratio,
            validation_ratio=args.validation_ratio,
            epochs=args.epochs,
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            batch_size=args.batch_size,
            torch_num_threads=args.torch_num_threads,
            price_floor=args.price_floor,
            cvar_alpha=args.cvar_alpha,
            rules=_load_rules(args.rules_json),
            logical_loss_weights=args.logical_loss_weights,
            validation_logic_weight=args.validation_logic_weight,
            smooth_hinge_tau=args.smooth_hinge_tau,
        )
    )
    print(f"Generated timepoints: {report['generated_timepoints']}")
    print(
        "OHLCV rule violations before/after repair: "
        f"{report['rule_counts_baseline']['total_rule_violations']}/"
        f"{report['rule_counts_repaired']['total_rule_violations']}"
    )
    print(f"Execution time: {report['execution_time_seconds']:.3f}s")
    print(f"Saved outputs: {output_dir.resolve()}")
    print(f"Warning: {report['fidelity_warning']}")


if __name__ == "__main__":
    main()
