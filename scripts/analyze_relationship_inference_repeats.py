import json
import statistics
from datetime import datetime
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


def _load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _load_runs(index_path: Path):
    index = _load_json(index_path)
    runs = []
    for run_path in index.get("runs", []):
        runs.append(_load_json(Path(run_path)))
    return runs


def _collect_metrics(runs, models):
    metrics = {m: {"direct": [], "indirect": [], "total": []} for m in models}
    for run in runs:
        for m in models:
            res = run.get(m, {})
            metrics[m]["direct"].append(res.get("direct_accuracy", 0))
            metrics[m]["indirect"].append(res.get("indirect_accuracy", 0))
            metrics[m]["total"].append(res.get("total_accuracy", 0))
    return metrics


def _mean_std(values):
    if not values:
        return {"mean": 0.0, "std": 0.0, "n": 0}
    mean = statistics.mean(values)
    std = statistics.pstdev(values) if len(values) > 1 else 0.0
    return {"mean": mean, "std": std, "n": len(values)}


def _build_summary(metrics, models):
    summary = {}
    for m in models:
        summary[m] = {
            "direct": _mean_std(metrics[m]["direct"]),
            "indirect": _mean_std(metrics[m]["indirect"]),
            "total": _mean_std(metrics[m]["total"]),
        }
    return summary


def _save_csv(summary, out_path: Path, condition: str):
    lines = ["model,condition,metric,mean,std,n"]
    for model, data in summary.items():
        for metric, stats in data.items():
            lines.append(
                f"{model},{condition},{metric},{stats['mean']:.4f},{stats['std']:.4f},{stats['n']}"
            )
    out_path.write_text("\n".join(lines), encoding="utf-8")


def _save_markdown(summary, out_path: Path, condition: str, index_file: str):
    lines = []
    lines.append(f"# Relationship Inference Reproducibility ({condition})")
    lines.append("")
    lines.append(f"- Source index: `{index_file}`")
    lines.append("")
    lines.append("Model | Direct (mean+/-sd) | Indirect (mean+/-sd) | Total (mean+/-sd) | n")
    lines.append("---|---|---|---|---")
    for model, data in summary.items():
        n = data["direct"]["n"]
        lines.append(
            f"{model.upper()} | {data['direct']['mean']:.2f}+/-{data['direct']['std']:.2f} | "
            f"{data['indirect']['mean']:.2f}+/-{data['indirect']['std']:.2f} | "
            f"{data['total']['mean']:.2f}+/-{data['total']['std']:.2f} | {n}"
        )
    out_path.write_text("\n".join(lines), encoding="utf-8")


def _plot_metric(metric, models, baseline_summary, prompt_summary, out_path: Path):
    labels = [m.upper() for m in models]
    x = np.arange(len(labels))
    width = 0.35

    baseline_means = [baseline_summary[m][metric]["mean"] for m in models]
    baseline_std = [baseline_summary[m][metric]["std"] for m in models]
    prompt_means = [prompt_summary[m][metric]["mean"] for m in models]
    prompt_std = [prompt_summary[m][metric]["std"] for m in models]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(
        x - width / 2,
        baseline_means,
        width,
        yerr=baseline_std,
        capsize=4,
        label="Baseline (no indirect prompt)",
        color="#4c78a8",
        alpha=0.8,
    )
    ax.bar(
        x + width / 2,
        prompt_means,
        width,
        yerr=prompt_std,
        capsize=4,
        label="Prompt (multi-hop instruction)",
        color="#f58518",
        alpha=0.8,
    )

    title_map = {
        "direct": "Direct (1-hop)",
        "indirect": "Indirect (2-hop)",
        "total": "Total",
    }
    ax.set_title(f"Relationship Inference Reproducibility - {title_map[metric]}")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Accuracy")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for i, (b, p) in enumerate(zip(baseline_means, prompt_means)):
        ax.text(i - width / 2, b + 0.02, f"{b:.2f}", ha="center", fontsize=9)
        ax.text(i + width / 2, p + 0.02, f"{p:.2f}", ha="center", fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main():
    root = Path(__file__).resolve().parents[1]
    results_dir = root / "results"
    models = ["base", "vector", "tim", "getm"]

    baseline_indices = sorted(
        results_dir.glob("relationship_inference_baseline_repeat_index_*.json"),
        key=lambda p: p.stat().st_mtime,
    )
    prompt_indices = sorted(
        results_dir.glob("relationship_inference_prompt_repeat_index_*.json"),
        key=lambda p: p.stat().st_mtime,
    )

    if not baseline_indices or not prompt_indices:
        raise SystemExit("Missing baseline or prompt repeat index files.")

    baseline_index = baseline_indices[-1]
    prompt_index = prompt_indices[-1]

    baseline_runs = _load_runs(baseline_index)
    prompt_runs = _load_runs(prompt_index)

    baseline_metrics = _collect_metrics(baseline_runs, models)
    prompt_metrics = _collect_metrics(prompt_runs, models)

    baseline_summary = _build_summary(baseline_metrics, models)
    prompt_summary = _build_summary(prompt_metrics, models)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    summary = {
        "baseline_index": baseline_index.name,
        "prompt_index": prompt_index.name,
        "baseline": baseline_summary,
        "prompt": prompt_summary,
    }
    summary_path = results_dir / f"relationship_inference_repro_summary_{stamp}.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    _save_csv(
        baseline_summary,
        results_dir / f"relationship_inference_repro_baseline_{stamp}.csv",
        "baseline",
    )
    _save_csv(
        prompt_summary,
        results_dir / f"relationship_inference_repro_prompt_{stamp}.csv",
        "prompt",
    )
    _save_markdown(
        baseline_summary,
        results_dir / f"relationship_inference_repro_baseline_{stamp}.md",
        "baseline",
        baseline_index.name,
    )
    _save_markdown(
        prompt_summary,
        results_dir / f"relationship_inference_repro_prompt_{stamp}.md",
        "prompt",
        prompt_index.name,
    )

    _plot_metric(
        "direct",
        models,
        baseline_summary,
        prompt_summary,
        results_dir / f"relationship_inference_repro_direct_{stamp}.png",
    )
    _plot_metric(
        "indirect",
        models,
        baseline_summary,
        prompt_summary,
        results_dir / f"relationship_inference_repro_indirect_{stamp}.png",
    )
    _plot_metric(
        "total",
        models,
        baseline_summary,
        prompt_summary,
        results_dir / f"relationship_inference_repro_total_{stamp}.png",
    )

    print(f"Summary saved: {summary_path}")


if __name__ == "__main__":
    main()
