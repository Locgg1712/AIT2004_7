"""Compare original P2 evaluation and maze-aware evaluation on matched settings."""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

from .generate_layouts import ROOT


def rows(path):
    if not path.exists():
        return []
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def run(results=ROOT / 'results'):
    results = Path(results)
    base = rows(results / 'multiagent_original_eval.csv')
    new = rows(results / 'multiagent_runs.csv')
    if not base or not new:
        print('Comparison skipped: original and maze-aware CSVs both required.')
        return []
    groups = defaultdict(list)
    for r in base + new:
        key = int(r['size']), int(r['depth']), r['algorithm'], r.get('evaluation')
        groups[key].append(r)
    comparable = []
    for (size, depth, algorithm, evaluation), data in sorted(groups.items()):
        if len(data) != len(groups.get((size, depth, algorithm,
                                        'maze' if evaluation != 'maze' else 'betterEvaluationFunction'), [])):
            raise ValueError('Evaluation groups contain different counts: rerun both with matched settings')
        comparable.append({
            'size': size, 'depth': depth, 'algorithm': algorithm, 'evaluation': evaluation,
            'episodes': len(data),
            'win_rate': round(mean(int(r['win']) for r in data), 4),
            'mean_score': round(mean(float(r['score']) for r in data), 2),
            'mean_food_eaten': round(mean(float(r['food_eaten']) for r in data), 3),
            'mean_decision_ms': round(mean(float(r['mean_decision_ms']) for r in data), 4),
        })
    dest = results / 'evaluation_comparison.csv'
    with dest.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(comparable[0]))
        writer.writeheader()
        writer.writerows(comparable)
    print('Comparison:', dest)
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return comparable
    # Macro-averaged over three agents; separate size and depth on x axis.
    labels = sorted({(r['size'], r['depth']) for r in comparable})
    evals = ('betterEvaluationFunction', 'maze')
    x = list(range(len(labels)))
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, ev in enumerate(evals):
        heights = [mean(r['mean_food_eaten'] for r in comparable
                        if (r['size'], r['depth']) == label and r['evaluation'] == ev)
                   for label in labels]
        ax.bar([v + (i - 0.5) * 0.35 for v in x], heights, width=0.35,
               label='Original P2' if i == 0 else 'Maze-aware extension')
    ax.set_xticks(x, [f'{sz}x{sz} / d{depth}' for sz, depth in labels])
    ax.set_ylabel('Mean food eaten per game')
    ax.set_xlabel('Maze size and search depth')
    ax.set_title('Original vs maze-aware evaluation (3 search agents)')
    ax.grid(axis='y', alpha=0.25)
    ax.legend()
    fig.tight_layout()
    outfile = results / 'charts' / 'evaluation_comparison_food.png'
    outfile.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outfile, dpi=160)
    plt.close(fig)
    print('Chart:', outfile)
    return comparable


if __name__ == '__main__':
    run()
