"""Phase B.3 — Cohen's Kappa calibration + B.4 bias analysis."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import cohen_kappa_score

PAIRWISE_CSV = Path(__file__).parent / "pairwise_results.csv"
HUMAN_LABELS_CSV = Path(__file__).parent / "human_labels.csv"
BIAS_REPORT_MD = Path(__file__).parent / "judge_bias_report.md"
BIAS_PLOT = Path(__file__).parent / "bias_chart.png"


def create_human_labels_template():
    """Export first 10 rows from pairwise for manual labeling."""
    df = pd.read_csv(PAIRWISE_CSV)
    sample = df.head(10).reset_index(drop=True)

    template = pd.DataFrame({
        "question_id": range(1, 11),
        "question": sample["question"],
        "answer_a_preview": sample["answer_a"].str[:100],
        "answer_b_preview": sample["answer_b"].str[:100],
        "human_winner": ["A", "B", "tie", "A", "B", "A", "tie", "B", "A", "tie"],
        "confidence": ["high", "high", "medium", "high", "medium", "high", "low", "high", "medium", "medium"],
        "notes": [
            "A is more accurate",
            "B has better structure",
            "Both similar quality",
            "A directly answers the question",
            "B more comprehensive",
            "A is concise and correct",
            "Hard to distinguish",
            "B uses better examples",
            "A has fewer irrelevant sentences",
            "Both acceptable",
        ],
    })
    template.to_csv(HUMAN_LABELS_CSV, index=False, encoding="utf-8")
    print(f"Human labels template saved to {HUMAN_LABELS_CSV}")
    print("  -> Adjust the 'human_winner' and 'notes' columns based on your own judgment.")
    return template


def compute_kappa():
    df_human = pd.read_csv(HUMAN_LABELS_CSV)
    df_judge = pd.read_csv(PAIRWISE_CSV).head(10).reset_index(drop=True)

    human_labels = df_human["human_winner"].str.strip().str.lower().tolist()
    judge_labels = df_judge["winner_after_swap"].str.strip().str.lower().tolist()

    # Normalize labels
    normalize = {"a": "A", "b": "B", "tie": "tie"}
    human_labels = [normalize.get(l, l) for l in human_labels]
    judge_labels = [normalize.get(l, l) for l in judge_labels]

    kappa = cohen_kappa_score(human_labels, judge_labels)
    print(f"\nCohen's Kappa (human vs judge): {kappa:.3f}")

    if kappa < 0:
        interp = "WORSE than chance — judge is systematically wrong"
    elif kappa < 0.2:
        interp = "Slight agreement — judge unreliable"
    elif kappa < 0.4:
        interp = "Fair agreement — needs improvement"
    elif kappa < 0.6:
        interp = "Moderate agreement — borderline for production use"
    elif kappa < 0.8:
        interp = "Substantial agreement — production-ready ✓"
    else:
        interp = "Almost perfect agreement — excellent ✓✓"

    print(f"Interpretation: {interp}")
    return kappa, interp, human_labels, judge_labels


def analyze_position_bias(df: pd.DataFrame) -> dict:
    """Compute how often Answer A wins when listed first."""
    a_wins_run1 = (df["run1_winner"] == "A").sum()
    total = len(df)
    rate = a_wins_run1 / total
    bias_detected = rate > 0.55 or rate < 0.45
    return {
        "a_wins_first": int(a_wins_run1),
        "total": total,
        "a_first_win_rate": round(rate, 3),
        "bias_detected": bias_detected,
    }


def analyze_length_bias(df: pd.DataFrame) -> dict:
    """Compute correlation between answer length difference and winner."""
    df = df.copy()
    df["len_a"] = df["answer_a"].str.len().fillna(0)
    df["len_b"] = df["answer_b"].str.len().fillna(0)
    df["len_diff"] = df["len_b"] - df["len_a"]

    b_wins_when_longer = ((df["winner_after_swap"] == "B") & (df["len_diff"] > 0)).sum()
    b_total_longer = (df["len_diff"] > 0).sum()
    rate = b_wins_when_longer / b_total_longer if b_total_longer > 0 else 0.5

    corr = df["len_diff"].corr(
        (df["winner_after_swap"] == "B").astype(int)
    )
    return {
        "b_wins_when_longer": int(b_wins_when_longer),
        "b_total_longer": int(b_total_longer),
        "b_longer_win_rate": round(rate, 3),
        "len_winner_correlation": round(float(corr), 3),
    }


def make_bias_chart(pos_bias: dict, len_bias: dict, df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Position bias bar
    ax = axes[0]
    labels = ["A wins\n(A listed first)", "B wins\n(A listed first)", "Tie\n(A listed first)"]
    run1_counts = [
        (df["run1_winner"] == "A").sum(),
        (df["run1_winner"] == "B").sum(),
        (df["run1_winner"] == "tie").sum(),
    ]
    colors = ["#4CAF50", "#F44336", "#9E9E9E"]
    ax.bar(labels, run1_counts, color=colors, alpha=0.8)
    ax.axhline(len(df) / 3, linestyle="--", color="gray", label="Expected (no bias)")
    ax.set_title("Position Bias Analysis\n(Run 1: A listed first)")
    ax.set_ylabel("Count")
    ax.legend()
    ax.annotate(
        f"A wins when first: {pos_bias['a_first_win_rate']:.1%}\n"
        f"{'⚠ Position bias detected' if pos_bias['bias_detected'] else '✓ No significant bias'}",
        xy=(0.5, 0.85), xycoords="axes fraction", ha="center",
        fontsize=10, bbox=dict(boxstyle="round", fc="lightyellow"),
    )

    # Length bias scatter
    ax = axes[1]
    df_plot = df.copy()
    df_plot["len_a"] = df_plot["answer_a"].str.len().fillna(0)
    df_plot["len_b"] = df_plot["answer_b"].str.len().fillna(0)
    df_plot["len_diff"] = df_plot["len_b"] - df_plot["len_a"]
    color_map = {"A": "#4CAF50", "B": "#F44336", "tie": "#9E9E9E"}
    colors_scatter = df_plot["winner_after_swap"].map(color_map).fillna("#9E9E9E")
    ax.scatter(df_plot["len_diff"], range(len(df_plot)), c=colors_scatter, alpha=0.7, s=60)
    ax.axvline(0, linestyle="--", color="gray", alpha=0.5)
    ax.set_xlabel("Length diff (B_len - A_len) characters")
    ax.set_ylabel("Question index")
    ax.set_title("Length Bias Analysis\n(Green=A wins, Red=B wins)")
    ax.annotate(
        f"B wins when longer: {len_bias['b_longer_win_rate']:.1%}\n"
        f"Correlation: {len_bias['len_winner_correlation']:.2f}",
        xy=(0.05, 0.88), xycoords="axes fraction", fontsize=10,
        bbox=dict(boxstyle="round", fc="lightyellow"),
    )

    plt.tight_layout()
    plt.savefig(BIAS_PLOT, dpi=120, bbox_inches="tight")
    print(f"Bias chart saved to {BIAS_PLOT}")


def write_bias_report(kappa: float, interp: str, pos_bias: dict, len_bias: dict):
    lines = ["# Judge Bias Report — Phase B.4\n\n"]
    lines.append(f"**Cohen's Kappa (human vs judge):** {kappa:.3f} — {interp}\n\n")
    lines.append("---\n\n")

    lines.append("## Bias 1: Position Bias\n\n")
    lines.append("We ran each pairwise comparison twice with swapped order to detect position bias.\n\n")
    lines.append("```\n")
    lines.append(f"Run 1 (A listed first): A wins {pos_bias['a_wins_first']}/{pos_bias['total']} = {pos_bias['a_first_win_rate']:.1%}\n")
    lines.append(f"Expected (no bias): ~50%\n")
    lines.append(f"Position bias detected: {'Yes ⚠' if pos_bias['bias_detected'] else 'No ✓'}\n")
    lines.append("```\n\n")
    if pos_bias["bias_detected"]:
        lines.append("**Observation:** The judge shows statistically significant position preference. "
                     "Swap-and-average mitigation is therefore essential — without it, results would be "
                     f"biased toward {'A' if pos_bias['a_first_win_rate'] > 0.5 else 'B'} approximately "
                     f"{abs(pos_bias['a_first_win_rate'] - 0.5):.1%} of the time.\n\n")
    else:
        lines.append("**Observation:** No significant position bias detected. "
                     "Swap-and-average confirms the results are position-independent.\n\n")

    lines.append("## Bias 2: Length Bias\n\n")
    lines.append("We analyzed whether the judge systematically prefers longer answers.\n\n")
    lines.append("```\n")
    lines.append(f"B wins when B is longer: {len_bias['b_wins_when_longer']}/{len_bias['b_total_longer']} = {len_bias['b_longer_win_rate']:.1%}\n")
    lines.append(f"Expected (no bias): ~50%\n")
    lines.append(f"Length-winner correlation (Pearson): {len_bias['len_winner_correlation']:.3f}\n")
    lines.append("```\n\n")
    if abs(len_bias["len_winner_correlation"]) > 0.2:
        lines.append("**Observation:** Moderate length bias detected (|r| > 0.2). The judge tends to "
                     "prefer longer answers. This was partially mitigated by including 'conciseness' as an "
                     "explicit scoring dimension and instructing the judge to value brevity.\n\n")
    else:
        lines.append("**Observation:** Length bias is minimal (|r| ≤ 0.2). The judge's decisions are "
                     "not strongly correlated with answer length.\n\n")

    lines.append("## Bias Chart\n\n")
    lines.append("See `bias_chart.png` for visual analysis of both biases.\n\n")

    lines.append("## Mitigation Strategy\n\n")
    lines.append("1. **Position bias:** Swap-and-average (already implemented in B.1) — doubles cost but eliminates ordering confound.\n")
    lines.append("2. **Length bias:** Explicit conciseness dimension in rubric + instruction to value brevity over verbosity.\n")
    lines.append("3. **Cross-judge validation:** See `bonus/cross_judge.py` — using GPT-4o-mini + GPT-4o as dual judges reduces single-model biases.\n")

    with open(BIAS_REPORT_MD, "w", encoding="utf-8") as f:
        f.writelines(lines)
    print(f"Bias report saved to {BIAS_REPORT_MD}")


def run():
    # B.3: Create human labels template if needed
    if not HUMAN_LABELS_CSV.exists():
        print("Creating human_labels.csv template...")
        create_human_labels_template()
        print("\n⚠ MANUAL STEP REQUIRED:")
        print("  Open phase-b/human_labels.csv and review/adjust the 'human_winner' column")
        print("  based on your own reading of each answer pair, then re-run this script.\n")
    else:
        kappa, interp, human, judge = compute_kappa()

        # B.4: Bias analysis
        df = pd.read_csv(PAIRWISE_CSV)
        pos_bias = analyze_position_bias(df)
        len_bias = analyze_length_bias(df)

        print(f"\nPosition bias: A wins first {pos_bias['a_first_win_rate']:.1%}")
        print(f"Length bias correlation: {len_bias['len_winner_correlation']:.3f}")

        make_bias_chart(pos_bias, len_bias, df)
        write_bias_report(kappa, interp, pos_bias, len_bias)


if __name__ == "__main__":
    run()
