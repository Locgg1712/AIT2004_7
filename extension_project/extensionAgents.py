
from __future__ import annotations

import heapq
import time
from game import Actions, Agent, Directions
from multiAgents import AlphaBetaAgent, ExpectimaxAgent, MinimaxAgent
from util import manhattanDistance

from extension.features import bfs_bounded_distances, bfs_nearest_food_distance, walkable_degree


def mazeAwareEvaluationFunction(state):
    """Fast BFS maze-aware evaluation function for P2 multiagent agents."""
    if state.isWin():
        return 1_000_000.0 + state.getScore()
    if state.isLose():
        return -1_000_000.0 + state.getScore()

    pos = tuple(map(int, state.getPacmanPosition()))
    walls = state.getWalls()
    food = state.getFood()
    num_food = state.getNumFood()

    distance = bfs_nearest_food_distance(walls, food, pos)
    if distance >= 999:
        distance = 0

    value = state.getScore() - 3.0 * num_food - 2.8 * distance

    for ghost in state.getGhostStates():
        distance_g = manhattanDistance(pos, ghost.getPosition())
        if ghost.scaredTimer > 0:
            value += 13.0 / (1.0 + distance_g)
        elif distance_g <= 1:
            value -= 130.0
        elif distance_g <= 3:
            value -= 26.0 / max(1.0, distance_g)
    return value


def arenaEvaluationFunction(state):
    """Maze-aware evaluation tailored for multi-ghost + capsule scalable arenas."""
    if state.isWin():
        return 1_000_000.0 + state.getScore()
    if state.isLose():
        return -1_000_000.0 + state.getScore()

    pos = tuple(map(int, state.getPacmanPosition()))
    walls = state.getWalls()
    food = state.getFood()
    num_food = state.getNumFood()
    capsules = state.getCapsules()

    d_food = bfs_nearest_food_distance(walls, food, pos)
    if d_food >= 999:
        d_food = 0

    value = state.getScore() - 12.0 * num_food - 3.5 * d_food - 25.0 * len(capsules)

    local_dists = bfs_bounded_distances(walls, pos, max_dist=6)
    min_active = 999
    for ghost in state.getGhostStates():
        gx, gy = ghost.getPosition()
        gpos = (int(round(gx)), int(round(gy)))
        d = local_dists.get(gpos, 999)
        if ghost.scaredTimer > 1:
            if d <= 6 and d < ghost.scaredTimer:
                value += 45.0 / (1.0 + d)
        else:
            if d < min_active:
                min_active = d
            if d <= 1:
                value -= 500.0
            elif d == 2:
                value -= 90.0
            elif d <= 5:
                value -= 25.0 / d

    if min_active <= 5 and capsules:
        cap_d = min(local_dists.get(c, 999) for c in capsules)
        if cap_d <= 6:
            value += 35.0 / (1.0 + cap_d)

    if min_active <= 4 and walkable_degree(walls, pos) <= 1:
        value -= 60.0

    return value


class MazeMinimaxAgent(MinimaxAgent):
    def __init__(self, depth='2'):
        super().__init__(evalFn='extensionAgents.mazeAwareEvaluationFunction', depth=depth)


class MazeAlphaBetaAgent(AlphaBetaAgent):
    def __init__(self, depth='2'):
        super().__init__(evalFn='extensionAgents.mazeAwareEvaluationFunction', depth=depth)


class MazeExpectimaxAgent(ExpectimaxAgent):
    def __init__(self, depth='2'):
        super().__init__(evalFn='extensionAgents.mazeAwareEvaluationFunction', depth=depth)


class ArenaAlphaBetaAgent(AlphaBetaAgent):
    """Alpha-Beta agent with maze-aware evaluation, anti-stalling, and root action values."""

    def __init__(self, depth='1', stopPenalty='15.0', timeBudgetMs='0'):
        super().__init__(evalFn='extensionAgents.arenaEvaluationFunction', depth=depth)
        self.stop_penalty = float(stopPenalty)
        self.time_budget_s = float(timeBudgetMs) / 1000.0 if float(timeBudgetMs) > 0 else None
        self.last_pos = None
        self.hit_time_budget = False

    def _ab_value(self, state, agentIdx, depthLeft, alpha, beta, num_agents, deadline):
        evalFn = self.evaluationFunction
        if state.isWin() or state.isLose() or depthLeft == 0:
            return evalFn(state)
        if deadline is not None and time.perf_counter() >= deadline:
            self.hit_time_budget = True
            return evalFn(state)
        actions = state.getLegalActions(agentIdx)
        if not actions:
            return evalFn(state)
        if agentIdx == 0:
            val = float('-inf')
            ordered = [a for a in actions if a != Directions.STOP]
            if Directions.STOP in actions:
                ordered.append(Directions.STOP)
            for a in ordered:
                v = self._ab_value(state.generateSuccessor(0, a), 1, depthLeft, alpha, beta, num_agents, deadline)
                if a == Directions.STOP:
                    v -= self.stop_penalty
                if v > val:
                    val = v
                if val > beta:
                    return val
                if val > alpha:
                    alpha = val
            return val
        else:
            nxt = (agentIdx + 1) % num_agents
            nd = depthLeft - 1 if nxt == 0 else depthLeft
            val = float('inf')
            for a in actions:
                v = self._ab_value(state.generateSuccessor(agentIdx, a), nxt, nd, alpha, beta, num_agents, deadline)
                if v < val:
                    val = v
                if val < alpha:
                    return val
                if val < beta:
                    beta = val
            return val

    def getActionValues(self, gameState) -> dict[str, float]:
        """Compute exact root minimax values for every legal action (for soft-target distillation)."""
        rootActions = gameState.getLegalActions(0)
        if not rootActions:
            return {Directions.STOP: 0.0}
        num_agents = gameState.getNumAgents()
        self.hit_time_budget = False
        deadline = (time.perf_counter() + self.time_budget_s) if self.time_budget_s else None
        values = {}
        for a in rootActions:
            succ = gameState.generateSuccessor(0, a)
            v = self._ab_value(succ, 1, self.depth, float('-inf'), float('inf'), num_agents, deadline)
            if a == Directions.STOP:
                v -= self.stop_penalty
            elif self.last_pos is not None and tuple(map(int, succ.getPacmanPosition())) == self.last_pos:
                if succ.getNumFood() == gameState.getNumFood():
                    v -= 2.0
            values[a] = float(v)
        return values

    def getAction(self, gameState):
        rootActions = gameState.getLegalActions(0)
        if not rootActions:
            return Directions.STOP
        ordered_root = [a for a in rootActions if a != Directions.STOP]
        if Directions.STOP in rootActions:
            ordered_root.append(Directions.STOP)

        num_agents = gameState.getNumAgents()
        cur_pos = tuple(map(int, gameState.getPacmanPosition()))
        self.hit_time_budget = False
        deadline = (time.perf_counter() + self.time_budget_s) if self.time_budget_s else None
        alpha, beta = float('-inf'), float('inf')
        bestValue = float('-inf')
        bestAction = ordered_root[0]
        for a in ordered_root:
            succ = gameState.generateSuccessor(0, a)
            v = self._ab_value(succ, 1, self.depth, alpha, beta, num_agents, deadline)
            if a == Directions.STOP:
                v -= self.stop_penalty
            elif self.last_pos is not None and tuple(map(int, succ.getPacmanPosition())) == self.last_pos:
                if succ.getNumFood() == gameState.getNumFood():
                    v -= 2.0
            if v > bestValue:
                bestValue = v
                bestAction = a
            if bestValue > alpha:
                alpha = bestValue
        self.last_pos = cur_pos
        return bestAction


class ArenaExpectimaxAgent(ExpectimaxAgent):
    """Expectimax agent with maze-aware evaluation, anti-stalling, and root action values."""

    def __init__(self, depth='1', stopPenalty='15.0', timeBudgetMs='0'):
        super().__init__(evalFn='extensionAgents.arenaEvaluationFunction', depth=depth)
        self.stop_penalty = float(stopPenalty)
        self.time_budget_s = float(timeBudgetMs) / 1000.0 if float(timeBudgetMs) > 0 else None
        self.last_pos = None
        self.hit_time_budget = False

    def _expectimax_value(self, state, agentIdx, depthLeft, num_agents, deadline):
        evalFn = self.evaluationFunction
        if state.isWin() or state.isLose() or depthLeft == 0:
            return evalFn(state)
        if deadline is not None and time.perf_counter() >= deadline:
            self.hit_time_budget = True
            return evalFn(state)
        actions = state.getLegalActions(agentIdx)
        if agentIdx == 0:
            if not actions:
                return evalFn(state)
            best = float('-inf')
            for a in actions:
                v = self._expectimax_value(state.generateSuccessor(0, a), 1, depthLeft, num_agents, deadline)
                if a == Directions.STOP:
                    v -= self.stop_penalty
                if v > best:
                    best = v
            return best
        else:
            nxt = (agentIdx + 1) % num_agents
            nd = depthLeft - 1 if nxt == 0 else depthLeft
            if not actions:
                return self._expectimax_value(state, nxt, nd, num_agents, deadline)
            total = 0.0
            for a in actions:
                total += self._expectimax_value(state.generateSuccessor(agentIdx, a), nxt, nd, num_agents, deadline)
            return total / len(actions)

    def getActionValues(self, gameState) -> dict[str, float]:
        """Compute expected values for every legal action at the root."""
        rootActions = gameState.getLegalActions(0)
        if not rootActions:
            return {Directions.STOP: 0.0}
        num_agents = gameState.getNumAgents()
        self.hit_time_budget = False
        deadline = (time.perf_counter() + self.time_budget_s) if self.time_budget_s else None
        values = {}
        for a in rootActions:
            succ = gameState.generateSuccessor(0, a)
            v = self._expectimax_value(succ, 1, self.depth, num_agents, deadline)
            if a == Directions.STOP:
                v -= self.stop_penalty
            elif self.last_pos is not None and tuple(map(int, succ.getPacmanPosition())) == self.last_pos:
                if succ.getNumFood() == gameState.getNumFood():
                    v -= 2.0
            values[a] = float(v)
        return values

    def getAction(self, gameState):
        rootActions = gameState.getLegalActions(0)
        if not rootActions:
            return Directions.STOP
        ordered_root = [a for a in rootActions if a != Directions.STOP]
        if Directions.STOP in rootActions:
            ordered_root.append(Directions.STOP)

        cur_pos = tuple(map(int, gameState.getPacmanPosition()))
        values = self.getActionValues(gameState)
        bestAction = max(ordered_root, key=lambda a: values[a])
        self.last_pos = cur_pos
        return bestAction


class PlanningTeacherAgent(Agent):
    """Strong-but-slow Planning Teacher (depth=2) for Project 5 Policy Distillation.

    Uses ArenaExpectimaxAgent(depth=2) for RandomGhost environments and
    ArenaAlphaBetaAgent(depth=2) for adversarial DirectionalGhost environments.
    """

    def __init__(self, depth='2', ghostType='RandomGhost', stopPenalty='15.0', timeBudgetMs='0'):
        super().__init__()
        self.depth = int(depth)
        self.ghost_type = ghostType
        if ghostType == 'DirectionalGhost':
            self.planner = ArenaAlphaBetaAgent(depth=str(self.depth), stopPenalty=stopPenalty, timeBudgetMs=timeBudgetMs)
        else:
            self.planner = ArenaExpectimaxAgent(depth=str(self.depth), stopPenalty=stopPenalty, timeBudgetMs=timeBudgetMs)

    @property
    def hit_time_budget(self) -> bool:
        return self.planner.hit_time_budget

    def getActionValues(self, gameState) -> dict[str, float]:
        return self.planner.getActionValues(gameState)

    def getAction(self, gameState):
        return self.planner.getAction(gameState)


class AStarReplanningAgent(Agent):
    """Project 1 (A* Search) adapted via online replanning for multi-ghost arenas."""

    def __init__(self, ghostPenalty='25.0'):
        super().__init__()
        self.ghost_penalty = float(ghostPenalty)
        self.total_expanded = 0

    def getAction(self, state):
        legal = state.getLegalActions(0)
        if not legal:
            return Directions.STOP
        non_stop = [a for a in legal if a != Directions.STOP]
        if not non_stop:
            return Directions.STOP

        walls = state.getWalls()
        food = state.getFood()
        food_list = food.asList()
        if not food_list:
            return non_stop[0]

        start = tuple(map(int, state.getPacmanPosition()))
        width, height = walls.width, walls.height
        wall_data = walls.data

        danger = {}
        active_ghosts = []
        for ghost in state.getGhostStates():
            if ghost.scaredTimer <= 1:
                gx, gy = ghost.getPosition()
                gpos = (int(round(gx)), int(round(gy)))
                active_ghosts.append(gpos)
                danger[gpos] = self.ghost_penalty * 4.0
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    adj = (gpos[0] + dx, gpos[1] + dy)
                    danger[adj] = max(danger.get(adj, 0.0), self.ghost_penalty)

        target = min(food_list, key=lambda f: abs(f[0] - start[0]) + abs(f[1] - start[1]))

        pq = [(abs(target[0] - start[0]) + abs(target[1] - start[1]), 0.0, start, None)]
        best_g = {start: 0.0}
        expanded = 0
        food_data = food.data
        max_expand = min(800, width * height)

        best_fallback = None
        while pq and expanded < max_expand:
            _, g, pos, first_action = heapq.heappop(pq)
            if g > best_g.get(pos, float('inf')):
                continue
            if first_action is not None and food_data[pos[0]][pos[1]]:
                self.total_expanded += expanded
                return first_action
            expanded += 1
            x, y = pos
            for action in (Directions.NORTH, Directions.SOUTH, Directions.EAST, Directions.WEST):
                dx, dy = Actions.directionToVector(action)
                nx, ny = int(x + dx), int(y + dy)
                if 0 <= nx < width and 0 <= ny < height and not wall_data[nx][ny]:
                    nxt = (nx, ny)
                    step_cost = 1.0 + danger.get(nxt, 0.0)
                    ng = g + step_cost
                    if ng < best_g.get(nxt, float('inf')):
                        best_g[nxt] = ng
                        h = abs(target[0] - nx) + abs(target[1] - ny)
                        fa = action if first_action is None else first_action
                        if best_fallback is None:
                            best_fallback = fa
                        heapq.heappush(pq, (ng + h, ng, nxt, fa))

        self.total_expanded += expanded
        if active_ghosts:
            return max(
                non_stop,
                key=lambda a: min(
                    manhattanDistance(
                        (start[0] + Actions.directionToVector(a)[0], start[1] + Actions.directionToVector(a)[1]),
                        gpos
                    )
                    for gpos in active_ghosts
                )
            )
        return best_fallback if best_fallback in legal else non_stop[0]