"""Aggregate raw benchmark CSVs and export PNG charts for P1, P2, P3, and P5.

Requires matplotlib only for PNG output. Aggregated CSVs use standard library.
    python -m extension.plot_results
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from .generate_layouts import ROOT

RESULTS = ROOT / 'results'


def read_rows(path):
    path = Path(path)
    if not path.exists():
        return []
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def average(rows, name):
    return mean(float(r[name]) for r in rows) if rows else 0.0


def deviation(rows, name):
    return stdev(float(r[name]) for r in rows) if len(rows) >= 2 else 0.0


def save_csv(path, rows):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def aggregate_search(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(int(r['size']), r['algorithm'])].append(r)
    summary = []
    order = {'DFS': 0, 'BFS': 1, 'UCS': 2, 'A*': 3}
    for (size, algorithm), data in sorted(groups.items(), key=lambda e: (e[0][0], order[e[0][1]])):
        summary.append({
            'size': size, 'algorithm': algorithm, 'runs': len(data),
            'success_rate': round(average(data, 'success'), 4),
            'mean_runtime_ms': round(average(data, 'runtime_ms'), 6),
            'std_runtime_ms': round(deviation(data, 'runtime_ms'), 6),
            'mean_expanded_nodes': round(average(data, 'expanded_nodes'), 2),
            'mean_steps': round(average(data, 'steps'), 2),
            'mean_path_cost': round(average(data, 'path_cost'), 2),
        })
    return summary


def aggregate_multiagent(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(int(r['size']), r['algorithm'], int(r['depth']), r.get('evaluation', 'original'))].append(r)
    summary = []
    for (size, algorithm, depth, evaluation), data in sorted(groups.items()):
        summary.append({
            'size': size, 'algorithm': algorithm, 'depth': depth, 'evaluation': evaluation,
            'episodes': len(data),
            'win_rate': round(average(data, 'win'), 4),
            'loss_rate': round(average(data, 'lose'), 4),
            'timeout_rate': round(average(data, 'timeout'), 4),
            'mean_score': round(average(data, 'score'), 2),
            'std_score': round(deviation(data, 'score'), 2),
            'mean_food_eaten': round(average(data, 'food_eaten'), 3),
            'mean_decision_ms': round(average(data, 'mean_decision_ms'), 4),
            'mean_leaf_evaluations': round(average(data, 'leaf_evaluations'), 2),
        })
    return summary


def plot_grouped(summary, output_dir, label_field, x_field, y_field, ylabel, title, name, depth=None):
    import matplotlib.pyplot as plt
    data = [r for r in summary if depth is None or int(r.get('depth', depth)) == depth]
    if not data:
        return
    xlabels = sorted({int(r[x_field]) for r in data})
    series = list(dict.fromkeys(r[label_field] for r in data))
    xs = list(range(len(xlabels)))
    width = 0.72 / max(1, len(series))
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, label in enumerate(series):
        heights = [float(next((r[y_field] for r in data if int(r[x_field]) == size and r[label_field] == label), 0))
                   for size in xlabels]
        offsets = [x - 0.36 + (i + 0.5) * width for x in xs]
        ax.bar(offsets, heights, width=width, label=label)
    ax.set_xticks(xs, [f'{size}x{size}' for size in xlabels])
    ax.set_xlabel('Maze dimensions')
    ax.set_ylabel(ylabel)
    ax.set_title(title + (f' (depth={depth})' if depth else ''))
    ax.legend()
    ax.grid(axis='y', alpha=0.25)
    fig.tight_layout()
    dest = output_dir / name
    fig.savefig(dest, dpi=160)
    plt.close(fig)
    print('Chart:', dest)


def plot_arena_charts(result_dir: Path, chart_dir: Path):
    import matplotlib.pyplot as plt

    arena_summary = read_rows(result_dir / 'arena_summary.csv')
    if arena_summary:
        sizes = sorted({int(r['size']) for r in arena_summary})
        algos = list(dict.fromkeys(r['algorithm'] for r in arena_summary))
        fig, ax = plt.subplots(figsize=(9, 5))
        for algo in algos:
            ys = [float(next((r['mean_decision_ms'] for r in arena_summary if int(r['size']) == s and r['algorithm'] == algo), 0))
                  for s in sizes]
            ax.plot([f'{s}x{s}' for s in sizes], ys, marker='o', linewidth=2.2, label=algo)
        ax.set_xlabel('Arena Tier (Size & Ghosts)')
        ax.set_ylabel('Mean decision time (ms / step)')
        ax.set_title('Scalability: Decision Latency Across P1, P2, P3, P5')
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        p = chart_dir / 'arena_scaling_time.png'
        fig.savefig(p, dpi=160)
        plt.close(fig)
        print('Chart:', p)

        plot_grouped(arena_summary, chart_dir, 'algorithm', 'size', 'mean_food_completion',
                     'Mean food completion (fraction)', 'Unified Arena: Food Completion (P1/P2/P3/P5)',
                     'arena_food_completion.png')
        plot_grouped(arena_summary, chart_dir, 'algorithm', 'size', 'win_rate',
                     'Win rate (fraction)', 'Unified Arena: Win Rate (P1/P2/P3/P5)',
                     'arena_win_rate.png')

        max_sz = max(sizes)
        top = [r for r in arena_summary if int(r['size']) == max_sz]
        fig, ax = plt.subplots(figsize=(8.5, 5.2))
        for r in top:
            x = float(r['mean_decision_ms'])
            y = float(r['mean_food_completion']) * 100.0
            ax.scatter(x, y, s=140, zorder=3)
            ax.annotate(f"{r['algorithm']} (WR={float(r['win_rate'])*100:.0f}%)",
                        (x, y), xytext=(6, 6), textcoords='offset points', fontsize=9)
        ax.set_xlabel('Mean decision time (ms / step)  [Lower is faster]')
        ax.set_ylabel('Mean food completion (%)  [Higher is better]')
        ax.set_title(f'Efficiency vs Effectiveness Trade-off on {max_sz}x{max_sz} Arena')
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        p = chart_dir / 'arena_tradeoff_45x45.png'
        fig.savefig(p, dpi=160)
        plt.close(fig)
        print('Chart:', p)

    gen_rows = read_rows(result_dir / 'generalization_summary.csv')
    if gen_rows:
        regimes = list(dict.fromkeys(r['regime'] for r in gen_rows))
        algos = list(dict.fromkeys(r['algorithm'] for r in gen_rows))
        xs = list(range(len(regimes)))
        w = 0.35
        fig, ax = plt.subplots(figsize=(9.5, 5))
        for i, algo in enumerate(algos):
            ys = [float(next((r['mean_food_completion'] for r in gen_rows if r['regime'] == reg and r['algorithm'] == algo), 0)) * 100.0
                  for reg in regimes]
            ax.bar([x + (i - 0.5) * w for x in xs], ys, width=w, label=algo)
        ax.set_xticks(xs, regimes)
        ax.set_ylabel('Mean food completion (%)')
        ax.set_xlabel('Evaluation regime (trained ONLY on 15x15 s0,s1)')
        ax.set_title('Zero-Shot Generalization: P3 (Approx Q) vs P5 (MLP Policy)')
        ax.grid(axis='y', alpha=0.25)
        ax.legend()
        fig.tight_layout()
        p = chart_dir / 'generalization_p3_vs_p5.png'
        fig.savefig(p, dpi=160)
        plt.close(fig)
        print('Chart:', p)

    p3_hist = read_rows(result_dir / 'p3_training_history.csv')
    p5_hist = read_rows(result_dir / 'p5_training_history.csv')
    if p3_hist or p5_hist:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        if p3_hist:
            eps = [int(r['episode']) for r in p3_hist]
            scores = [float(r['score']) for r in p3_hist]
            axes[0].plot(eps, scores, alpha=0.35, label='Episode score')
            ma = [mean(scores[max(0, i - 4):i + 1]) for i in range(len(scores))]
            axes[0].plot(eps, ma, linewidth=2.2, label='5-ep moving avg')
            axes[0].set_title('P3 Approximate Q-Learning Curve (15x15)')
            axes[0].set_xlabel('Training Episode')
            axes[0].set_ylabel('Native Pac-Man Score')
            axes[0].grid(True, alpha=0.3)
            axes[0].legend()
        if p5_hist:
            epochs = [int(r['epoch']) for r in p5_hist]
            tr_loss = [float(r['train_loss']) for r in p5_hist]
            va_loss = [float(r['val_loss']) for r in p5_hist]
            va_acc = [float(r['val_acc']) * 100.0 for r in p5_hist]
            axes[1].plot(epochs, tr_loss, linewidth=2, label='Train CE Loss')
            axes[1].plot(epochs, va_loss, linewidth=2, label='Val CE Loss')
            axes[1].set_title(f'P5 Pure-NumPy MLP Training (Final Val Acc: {va_acc[-1]:.1f}%)')
            axes[1].set_xlabel('Epoch')
            axes[1].set_ylabel('Cross-Entropy Loss')
            axes[1].grid(True, alpha=0.3)
            axes[1].legend()
        fig.tight_layout()
        p = chart_dir / 'learning_curves_p3_p5.png'
        fig.savefig(p, dpi=160)
        plt.close(fig)
        print('Chart:', p)


def run(result_dir=RESULTS):
    result_dir = Path(result_dir)
    chart_dir = result_dir / 'charts'
    chart_dir.mkdir(parents=True, exist_ok=True)
    sr = read_rows(result_dir / 'search_runs.csv')
    mr = read_rows(result_dir / 'multiagent_runs.csv')
    search_summary = aggregate_search(sr) if sr else []
    multi_summary = aggregate_multiagent(mr) if mr else []
    if search_summary:
        save_csv(result_dir / 'search_summary.csv', search_summary)
    if multi_summary:
        save_csv(result_dir / 'multiagent_summary.csv', multi_summary)
    try:
        import matplotlib
        matplotlib.use('Agg')
    except ImportError:
        print('matplotlib not installed: summary CSVs were created; skipping PNG charts.')
        return search_summary, multi_summary
    if search_summary:
        for col, ylabel, filename in [
            ('mean_runtime_ms', 'Mean planning time (ms)', 'search_runtime.png'),
            ('mean_expanded_nodes', 'Mean expanded nodes', 'search_expanded.png'),
            ('mean_path_cost', 'Mean path cost (unit steps)', 'search_cost.png'),
        ]:
            plot_grouped(search_summary, chart_dir, 'algorithm', 'size', col,
                         ylabel, 'Search algorithm comparison', filename)
    if multi_summary:
        for depth in sorted({int(r['depth']) for r in multi_summary}):
            filtered = [r for r in multi_summary if r['depth'] == depth]
            ev = max(set(r['evaluation'] for r in filtered),
                     key=lambda key: sum(r['evaluation'] == key for r in filtered))
            filtered = [r for r in filtered if r['evaluation'] == ev]
            for col, ylabel, filename in [
                ('win_rate', 'Win rate (fraction)', f'multi_win_depth{depth}.png'),
                ('mean_score', 'Mean native Pac-Man score', f'multi_score_depth{depth}.png'),
                ('mean_decision_ms', 'Mean decision time (ms)', f'multi_time_depth{depth}.png'),
                ('mean_leaf_evaluations', 'Mean leaf evaluations / episode', f'multi_evals_depth{depth}.png'),
            ]:
                plot_grouped(filtered, chart_dir, 'algorithm', 'size', col, ylabel,
                             f'Multiagent comparison ({ev})', filename, depth=depth)
    plot_arena_charts(result_dir, chart_dir)
    return search_summary, multi_summary


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--results', type=Path, default=RESULTS)
    a = ap.parse_args()
    run(a.results)
