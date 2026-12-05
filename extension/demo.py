"""Simple capped ASCII demo of Project-2 algorithms (not a real-time GUI)."""
from __future__ import annotations

import argparse
import random
from time import sleep

import ghostAgents
import layout
import multiAgents
from pacman import GameState

from .benchmark_multiagent import AGENTS


def run(layout_name='ext_multi_10', agent_name='AlphaBeta', depth=2,
        max_moves=50, show_every=5, delay=0):
    lay = layout.getLayout(layout_name)
    if lay is None:
        raise ValueError('unknown layout: '+layout_name)
    state = GameState(); state.initialize(lay, lay.numGhosts)
    agent = AGENTS[agent_name](evalFn='extensionAgents.mazeAwareEvaluationFunction', depth=str(depth))
    ghosts = [ghostAgents.RandomGhost(i) for i in range(1, state.getNumAgents())]
    random.seed(20261130)
    print('Initial layout:', layout_name, '| agent:', agent_name, '| depth:', depth)
    print(state)
    for move in range(1, max_moves + 1):
        if state.isWin() or state.isLose():
            break
        action = agent.getAction(state)
        state = state.generateSuccessor(0, action)
        for ghost in ghosts:
            if state.isWin() or state.isLose():
                break
            state = state.generateSuccessor(ghost.index, ghost.getAction(state))
        if move % show_every == 0 or state.isWin() or state.isLose():
            print(f'\n[Pacman move {move}] action={action}; score={state.getScore():.1f}; food={state.getNumFood()}')
            print(state)
            if delay > 0:
                sleep(delay)
    outcome = 'WIN' if state.isWin() else 'LOSE' if state.isLose() else 'MAX MOVES REACHED'
    print(f'\nResult: {outcome}; score={state.getScore():.1f}; remaining food={state.getNumFood()}')
    return state


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--layout', default='ext_multi_10')
    p.add_argument('--agent', choices=tuple(AGENTS), default='AlphaBeta')
    p.add_argument('--depth', type=int, default=2)
    p.add_argument('--max-moves', type=int, default=50)
    p.add_argument('--show-every', type=int, default=5)
    p.add_argument('--delay', type=float, default=0)
    a=p.parse_args()
    if a.max_moves < 1 or a.show_every < 1 or a.depth < 1 or a.delay < 0:
        p.error('depth, max-moves, show-every must be >=1 and delay >= 0')
    run(a.layout, a.agent, a.depth, a.max_moves, a.show_every, a.delay)
