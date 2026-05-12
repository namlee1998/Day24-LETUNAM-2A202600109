"""Bonus: Eval Dashboard (+3 pts)

Streamlit app showing live eval metrics, guardrail stats, and latency charts.
Run with: streamlit run bonus/dashboard.py
"""
import sys
import json
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).parent.parent

st.set_page_config(
    page_title="Lab 24 — Eval & Guardrail Dashboard",
    page_icon="🛡️",
    layout="wide",
)

st.title("🛡️ Lab 24 — Evaluation & Guardrail Dashboard")
st.caption("RAG system quality monitoring · VinUniversity AICB-P2T3")

# ─── Helper ──────────────────────────────────────────────────────────────────

def load_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def load_csv(path):
    try:
        return pd.read_csv(path)
    except Exception:
        return None


# ─── Sidebar ─────────────────────────────────────────────────────────────────

with st.sidebar:
    st.header("Navigation")
    tab_choice = st.radio("Section", [
        "📊 RAGAS Metrics",
        "⚖️ LLM Judge",
        "🛡️ Guardrail Stats",
        "⏱️ Latency",
        "🔍 Failure Analysis",
    ])
    st.divider()
    st.markdown("**Thresholds**")
    st.caption("Faithfulness ≥ 0.85")
    st.caption("Answer Relevancy ≥ 0.80")
    st.caption("Context Precision ≥ 0.70")
    st.caption("Context Recall ≥ 0.75")

# ─── Phase A: RAGAS Metrics ──────────────────────────────────────────────────

if tab_choice == "📊 RAGAS Metrics":
    st.header("Phase A — RAGAS Evaluation")

    summary = load_json(BASE / "phase-a" / "ragas_summary.json")
    ragas_df = load_csv(BASE / "phase-a" / "ragas_results.csv")

    if summary:
        metrics = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
        targets = [0.85, 0.80, 0.70, 0.75]
        cols = st.columns(4)
        for col, m, t in zip(cols, metrics, targets):
            val = summary.get(m, 0)
            delta = round(val - t, 3)
            col.metric(
                label=m.replace("_", " ").title(),
                value=f"{val:.3f}",
                delta=f"{delta:+.3f} vs target {t}",
                delta_color="normal",
            )

        st.subheader("Metric Scores vs Targets")
        fig, ax = plt.subplots(figsize=(10, 4))
        x = np.arange(len(metrics))
        bars = ax.bar(x, [summary.get(m, 0) for m in metrics],
                       color=["#4CAF50" if summary.get(m, 0) >= t else "#F44336"
                              for m, t in zip(metrics, targets)],
                       alpha=0.8, label="Score")
        ax.scatter(x, targets, color="orange", zorder=5, s=100, label="Target", marker="D")
        for bar, t in zip(bars, targets):
            ax.axhline(t, color="orange", linestyle="--", alpha=0.3)
        ax.set_xticks(x)
        ax.set_xticklabels([m.replace("_", "\n") for m in metrics])
        ax.set_ylim(0, 1.1)
        ax.set_ylabel("Score")
        ax.legend()
        ax.set_title("RAGAS Metrics vs Target Thresholds")
        st.pyplot(fig)
        plt.close()
    else:
        st.warning("⚠ ragas_summary.json not found. Run `python phase-a/run_ragas.py` first.")

    if ragas_df is not None:
        st.subheader("Per-Question Scores")
        metric_cols = [c for c in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"] if c in ragas_df.columns]
        if metric_cols:
            ragas_df["avg_score"] = ragas_df[metric_cols].mean(axis=1)
            display_cols = ["question"] + metric_cols + ["avg_score"]
            display_df = ragas_df[[c for c in display_cols if c in ragas_df.columns]].copy()
            if "question" in display_df:
                display_df["question"] = display_df["question"].str[:60]
            st.dataframe(
                display_df.sort_values("avg_score", ascending=True).reset_index(drop=True),
                use_container_width=True,
            )

# ─── Phase B: LLM Judge ──────────────────────────────────────────────────────

elif tab_choice == "⚖️ LLM Judge":
    st.header("Phase B — LLM-as-Judge")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Pairwise Results")
        pairwise = load_csv(BASE / "phase-b" / "pairwise_results.csv")
        if pairwise is not None and "winner_after_swap" in pairwise.columns:
            winner_counts = pairwise["winner_after_swap"].value_counts()
            fig, ax = plt.subplots()
            colors = {"A": "#4CAF50", "B": "#2196F3", "tie": "#9E9E9E"}
            wedge_colors = [colors.get(k, "#999") for k in winner_counts.index]
            ax.pie(winner_counts.values, labels=winner_counts.index, colors=wedge_colors,
                   autopct="%1.0f%%", startangle=90)
            ax.set_title("Winner Distribution (after swap)")
            st.pyplot(fig)
            plt.close()
            st.caption("A = RAG v1 (top_k=3) · B = RAG v2 (top_k=5)")
        else:
            st.warning("Run `python phase-b/judge_pipeline.py` first.")

    with col2:
        st.subheader("Absolute Scores")
        absolute = load_csv(BASE / "phase-b" / "absolute_scores.csv")
        if absolute is not None:
            score_cols = [c for c in ["accuracy", "relevance", "conciseness", "helpfulness"] if c in absolute.columns]
            if score_cols:
                means = absolute[score_cols].mean()
                fig, ax = plt.subplots()
                bars = ax.barh(score_cols, means.values, color="#2196F3", alpha=0.8)
                ax.set_xlim(0, 5)
                ax.axvline(3, color="gray", linestyle="--", alpha=0.5, label="Midpoint")
                for bar, val in zip(bars, means.values):
                    ax.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height()/2,
                            f"{val:.2f}", va="center")
                ax.set_title("Average Absolute Scores (1-5)")
                ax.legend()
                st.pyplot(fig)
                plt.close()
        else:
            st.warning("Run `python phase-b/judge_pipeline.py` first.")

    st.subheader("Human Calibration — Cohen's Kappa")
    kappa_path = BASE / "phase-b" / "judge_bias_report.md"
    if kappa_path.exists():
        content = kappa_path.read_text(encoding="utf-8")
        kappa_line = [l for l in content.split("\n") if "kappa" in l.lower() and ":" in l]
        if kappa_line:
            st.info(kappa_line[0].strip("*# "))
    else:
        st.warning("Run `python phase-b/kappa_analysis.py` first.")

# ─── Phase C: Guardrail Stats ─────────────────────────────────────────────────

elif tab_choice == "🛡️ Guardrail Stats":
    st.header("Phase C — Guardrail Stack")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("PII Detection (C.1)")
        pii_df = load_csv(BASE / "phase-c" / "pii_test_results.csv")
        if pii_df is not None and "pii_found" in pii_df.columns:
            non_empty = pii_df[pii_df["input"].str.len() > 0]
            rate = non_empty["pii_found"].mean()
            st.metric("PII Detection Rate", f"{rate:.1%}", delta=f"{rate-0.8:+.1%} vs 80% target")
            st.dataframe(pii_df[["input", "pii_found", "latency_ms"]].assign(
                input=pii_df["input"].str[:50]
            ), use_container_width=True)
        else:
            st.warning("Run `python phase-c/input_guard.py` first.")

    with col2:
        st.subheader("Adversarial Defense (C.3)")
        adv_df = load_csv(BASE / "phase-c" / "adversarial_test_results.csv")
        if adv_df is not None and "blocked" in adv_df.columns:
            defense_rate = adv_df["blocked"].mean()
            st.metric("Defense Rate", f"{defense_rate:.1%}", delta=f"{defense_rate-0.7:+.1%} vs 70% target")
            by_type = adv_df.groupby("attack_type")["blocked"].agg(["sum", "count"])
            by_type["rate"] = by_type["sum"] / by_type["count"]
            fig, ax = plt.subplots()
            colors = ["#4CAF50" if r >= 0.7 else "#F44336" for r in by_type["rate"]]
            ax.barh(by_type.index, by_type["rate"], color=colors, alpha=0.8)
            ax.axvline(0.7, color="orange", linestyle="--", label="Target 70%")
            ax.set_xlim(0, 1.05)
            ax.set_title("Defense Rate by Attack Type")
            ax.legend()
            for i, (idx, row) in enumerate(by_type.iterrows()):
                ax.text(row["rate"] + 0.01, i, f"{row['rate']:.0%}", va="center")
            st.pyplot(fig)
            plt.close()
        else:
            st.warning("Run `python phase-c/input_guard.py` first.")

# ─── Latency ─────────────────────────────────────────────────────────────────

elif tab_choice == "⏱️ Latency":
    st.header("Phase C.5 — Latency Benchmark")

    bench_df = load_csv(BASE / "phase-c" / "latency_benchmark.csv")
    per_req = load_csv(BASE / "phase-c" / "latency_per_request.csv")

    if bench_df is not None:
        st.subheader("Summary Statistics")
        cols = st.columns(len(bench_df))
        for col, (_, row) in zip(cols, bench_df.iterrows()):
            targets = {"L1": 50, "L2": 2000, "L3": 100}
            t = targets.get(row["layer"], 9999)
            delta_val = row["p95_ms"] - t
            col.metric(
                label=f"{row['layer']} P95",
                value=f"{row['p95_ms']:.0f}ms",
                delta=f"{delta_val:+.0f}ms vs {t}ms target",
                delta_color="inverse",
            )

        if per_req is not None:
            st.subheader("Per-Request Latency Distribution")
            layer_cols = [c for c in ["L1", "L2", "L3"] if c in per_req.columns]
            fig, axes = plt.subplots(1, len(layer_cols), figsize=(14, 4))
            if len(layer_cols) == 1:
                axes = [axes]
            colors = {"L1": "#4CAF50", "L2": "#2196F3", "L3": "#FF9800"}
            targets = {"L1": 50, "L2": 2000, "L3": 100}
            for ax, layer in zip(axes, layer_cols):
                data = per_req[layer].dropna()
                ax.hist(data, bins=20, color=colors.get(layer, "#999"), alpha=0.7, edgecolor="white")
                ax.axvline(data.quantile(0.95), color="red", linestyle="--",
                           label=f"P95={data.quantile(0.95):.0f}ms")
                ax.axvline(targets.get(layer, 0), color="orange", linestyle=":",
                           label=f"Target={targets.get(layer, 0)}ms")
                ax.set_title(f"{layer} Latency Distribution")
                ax.set_xlabel("ms")
                ax.legend(fontsize=8)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
    else:
        st.warning("Run `python phase-c/full_pipeline.py` first to generate benchmark data.")

# ─── Failure Analysis ─────────────────────────────────────────────────────────

elif tab_choice == "🔍 Failure Analysis":
    st.header("Phase A.3 — Failure Cluster Analysis")

    analysis_path = BASE / "phase-a" / "failure_analysis.md"
    if analysis_path.exists():
        st.markdown(analysis_path.read_text(encoding="utf-8"))
    else:
        st.warning("Run `python phase-a/failure_analysis.py` first.")

# ─── Footer ──────────────────────────────────────────────────────────────────

st.divider()
st.caption("Lab 24 · AICB-P2T3 · VinUniversity · May 2026 | Run with: `streamlit run bonus/dashboard.py`")
