"""End-to-end pipeline for all 4 Projects (P1, P2, P3, P5).

Use --profile quick for fast verification (~1-2 min) and --profile full for final report runs.
"""
from __future__ import annotations

import argparse
from . import (
    benchmark_arena,
    benchmark_multiagent,
    benchmark_search,
    compare_evaluations,
    generate_layouts,
    generate_report,
    plot_results,
    visualize_layouts,
)


def run(profile='quick'):
    print('\n[1/6] Generating reproducible mazes (search, multi, and 15/30/45 arenas)')
    generate_layouts.generate()

    print('\n[2/6] Benchmarking P1 search (DFS, BFS, UCS, A*)')
    benchmark_search.run(repeats=3 if profile == 'quick' else 10)

    print('\n[3/6] Benchmarking P2 adversarial search on ext_multi')
    if profile == 'quick':
        benchmark_multiagent.run(sizes=(10, 20, 30), seeds=(0, 1),
                                 episodes=2, max_moves=60, depths=(1,), eval_fn='maze')
        benchmark_multiagent.run(sizes=(10, 20, 30), seeds=(0, 1),
                                 episodes=2, max_moves=60, depths=(1,),
                                 eval_fn='betterEvaluationFunction',
                                 output=generate_layouts.ROOT / 'results' / 'multiagent_original_eval.csv')
    else:
        benchmark_multiagent.run(sizes=(10, 20, 30), seeds=(0, 1, 2),
                                 episodes=3, max_moves=100, depths=(1, 2), eval_fn='maze')
        benchmark_multiagent.run(sizes=(10, 20, 30), seeds=(0, 1, 2),
                                 episodes=3, max_moves=100, depths=(1, 2),
                                 eval_fn='betterEvaluationFunction',
                                 output=generate_layouts.ROOT / 'results' / 'multiagent_original_eval.csv')

    print('\n[4/6] Training P3 (Approx Q) & P5 (MLP) + Unified 4-Project Arena Benchmark')
    benchmark_arena.run(profile=profile)

    print('\n[5/6] Aggregating CSVs and generating charts + layout previews')
    plot_results.run()
    compare_evaluations.run()
    visualize_layouts.run()

    print('\n[6/6] Updating Vietnamese report (BAO_CAO_MO_RONG.md)')
    generate_report.run()
    print('\nFinished! Check results/*.csv, results/charts/*.png, and BAO_CAO_MO_RONG.md')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--profile', choices=('quick', 'full'), default='quick')
    args = p.parse_args()
    run(args.profile)
