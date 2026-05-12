"""CI/CD eval gate script — exits with code 1 if any metric is below threshold."""
import argparse
import json
import sys
from pathlib import Path

SUMMARY_JSON = Path(__file__).parent.parent / "phase-a" / "ragas_summary.json"


def main():
    parser = argparse.ArgumentParser(description="RAGAS eval gate")
    parser.add_argument("--faithfulness", type=float, default=0.80)
    parser.add_argument("--answer_relevancy", type=float, default=0.75)
    parser.add_argument("--context_precision", type=float, default=0.65)
    parser.add_argument("--context_recall", type=float, default=0.70)
    args = parser.parse_args()

    thresholds = {
        "faithfulness": args.faithfulness,
        "answer_relevancy": args.answer_relevancy,
        "context_precision": args.context_precision,
        "context_recall": args.context_recall,
    }

    if not SUMMARY_JSON.exists():
        # Run evaluation if summary doesn't exist
        print("ragas_summary.json not found — running evaluation...")
        sys.path.insert(0, str(Path(__file__).parent.parent))
        from phase_a.run_ragas import run_evaluation
        run_evaluation()

    with open(SUMMARY_JSON, encoding="utf-8") as f:
        summary = json.load(f)

    print("\n=== RAGAS Eval Gate ===")
    print(f"{'Metric':<25} {'Score':>8} {'Threshold':>10} {'Status':>8}")
    print("-" * 55)

    failed = []
    for metric, threshold in thresholds.items():
        score = summary.get(metric, 0.0)
        passed = score >= threshold
        status = "PASS ✓" if passed else "FAIL ✗"
        print(f"{metric:<25} {score:>8.4f} {threshold:>10.4f} {status:>8}")
        if not passed:
            failed.append(f"{metric} = {score:.4f} (threshold: {threshold:.4f})")

    print()
    if failed:
        print("❌ EVAL GATE FAILED — the following metrics are below threshold:")
        for f in failed:
            print(f"   • {f}")
        sys.exit(1)
    else:
        print("✅ EVAL GATE PASSED — all metrics meet thresholds")
        sys.exit(0)


if __name__ == "__main__":
    main()
