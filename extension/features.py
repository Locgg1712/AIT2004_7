
from __future__ import annotations

from collections import deque
from game import Actions, Directions

FEATURE_NAMES = (
    'bias',
    'eats_food',
    'closest_food_proximity',
    'active_ghost_1_step',
    'active_ghost_2_steps',
    'closest_active_ghost_danger',
    'second_active_ghost_danger',
    'eats_scared_ghost',
    'scared_ghost_proximity',
    'eats_capsule',
    'capsule_proximity_under_threat',
    'is_stop',
    'dead_end_danger',
    'safe_reachable_area_r3',
    'escape_degree',
    'is_reverse_move',
)

NUM_FEATURES = len(FEATURE_NAMES)
_DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def bfs_nearest_food_distance(walls, food_grid, start: tuple[int, int]) -> int:
    """Fast BFS on actual walls returning maze distance to the nearest food pellet."""
    sx, sy = start
    if food_grid[sx][sy]:
        return 0
    width, height = walls.width, walls.height
    wall_data = walls.data
    food_data = food_grid.data
    seen = {start}
    queue = deque([(sx, sy, 0)])
    while queue:
        x, y, d = queue.popleft()
        nd = d + 1
        for dx, dy in _DIRS:
            nx, ny = x + dx, y + dy
            if 0 <= nx < width and 0 <= ny < height and not wall_data[nx][ny]:
                pos = (nx, ny)
                if pos not in seen:
                    if food_data[nx][ny]:
                        return nd
                    seen.add(pos)
                    queue.append((nx, ny, nd))
    return 999


def bfs_bounded_distances(walls, start: tuple[int, int], max_dist: int = 8) -> dict[tuple[int, int], int]:
    """Bounded BFS from start up to max_dist steps on actual walls."""
    sx, sy = start
    width, height = walls.width, walls.height
    wall_data = walls.data
    dists = {start: 0}
    queue = deque([(sx, sy, 0)])
    while queue:
        x, y, d = queue.popleft()
        if d >= max_dist:
            continue
        nd = d + 1
        for dx, dy in _DIRS:
            nx, ny = x + dx, y + dy
            if 0 <= nx < width and 0 <= ny < height and not wall_data[nx][ny]:
                pos = (nx, ny)
                if pos not in dists:
                    dists[pos] = nd
                    queue.append((nx, ny, nd))
    return dists


def walkable_degree(walls, pos: tuple[int, int]) -> int:
    """Number of non-wall 4-neighbors around pos."""
    x, y = pos
    width, height = walls.width, walls.height
    wall_data = walls.data
    deg = 0
    for dx, dy in _DIRS:
        nx, ny = x + dx, y + dy
        if 0 <= nx < width and 0 <= ny < height and not wall_data[nx][ny]:
            deg += 1
    return deg


def safe_reachable_area(walls, start: tuple[int, int], blocked: set[tuple[int, int]], max_dist: int = 3) -> float:
    """Normalized count of cells reachable within max_dist steps avoiding blocked ghost cells."""
    if start in blocked:
        return 0.0
    width, height = walls.width, walls.height
    wall_data = walls.data
    seen = {start}
    queue = deque([(start[0], start[1], 0)])
    while queue:
        x, y, d = queue.popleft()
        if d >= max_dist:
            continue
        nd = d + 1
        for dx, dy in _DIRS:
            nx, ny = x + dx, y + dy
            if 0 <= nx < width and 0 <= ny < height and not wall_data[nx][ny]:
                pos = (nx, ny)
                if pos not in seen and pos not in blocked:
                    seen.add(pos)
                    queue.append((nx, ny, nd))
    return min(1.0, len(seen) / 16.0)


def extract_state_action_features(state, action) -> list[float]:
    """Extract 16 size-invariant tactical features for (state, action) in [0, 1]."""
    walls = state.getWalls()
    food = state.getFood()
    capsules = set(state.getCapsules())
    pac_state = state.getPacmanState()
    px, py = pac_state.getPosition()
    cur_dir = pac_state.getDirection()
    dx, dy = Actions.directionToVector(action)
    nx, ny = int(round(px + dx)), int(round(py + dy))
    next_pos = (nx, ny)

    eats_food = 1.0 if food[nx][ny] else 0.0
    if eats_food:
        food_prox = 1.0
    else:
        d_food = bfs_nearest_food_distance(walls, food, next_pos)
        food_prox = 1.0 / (1.0 + d_food) if d_food < 999 else 0.0

    local_dists = bfs_bounded_distances(walls, next_pos, max_dist=8)

    active_1 = 0
    active_2 = 0
    active_dists = []
    active_danger_cells: set[tuple[int, int]] = set()
    eats_scared = 0.0
    best_scared_prox = 0.0

    for ghost in state.getGhostStates():
        gx, gy = ghost.getPosition()
        gpos = (int(round(gx)), int(round(gy)))
        d = local_dists.get(gpos, 999)
        if ghost.scaredTimer > 1:
            if d == 0:
                eats_scared = 1.0
            if d < ghost.scaredTimer and d <= 8:
                prox = 1.0 / (1.0 + d)
                if prox > best_scared_prox:
                    best_scared_prox = prox
        else:
            active_dists.append(d)
            active_danger_cells.add(gpos)
            for ddx, ddy in _DIRS:
                active_danger_cells.add((gpos[0] + ddx, gpos[1] + ddy))
            if d <= 1:
                active_1 += 1
            elif d == 2:
                active_2 += 1

    active_dists.sort()
    min_active_dist = active_dists[0] if active_dists else 999
    second_active_dist = active_dists[1] if len(active_dists) >= 2 else 999

    active_danger = (1.0 / (1.0 + min_active_dist)) if min_active_dist <= 6 else 0.0
    second_active_danger = (1.0 / (1.0 + second_active_dist)) if second_active_dist <= 7 else 0.0
    eats_capsule = 1.0 if next_pos in capsules else 0.0

    cap_prox = 0.0
    if min_active_dist <= 6 and capsules:
        for cpos in capsules:
            dc = local_dists.get(cpos, 999)
            if dc <= 8:
                p = 1.0 / (1.0 + dc)
                if p > cap_prox:
                    cap_prox = p

    is_stop = 1.0 if action == Directions.STOP else 0.0
    deg = walkable_degree(walls, next_pos)
    dead_end_danger = 1.0 if (deg <= 1 and min_active_dist <= 5) else 0.0

    safe_area = safe_reachable_area(walls, next_pos, active_danger_cells, max_dist=3)

    width, height = walls.width, walls.height
    wall_data = walls.data
    safe_exits = 0
    for ddx, ddy in _DIRS:
        ex, ey = nx + ddx, ny + ddy
        if 0 <= ex < width and 0 <= ey < height and not wall_data[ex][ey]:
            if (ex, ey) not in active_danger_cells:
                safe_exits += 1
    escape_degree = safe_exits / 4.0

    reverse_dir = Directions.REVERSE.get(cur_dir, Directions.STOP)
    is_reverse = 1.0 if (action != Directions.STOP and action == reverse_dir and eats_food == 0.0 and eats_capsule == 0.0) else 0.0

    return [
        1.0,                            # 0: bias
        eats_food,                      # 1: eats_food
        food_prox,                      # 2: closest_food_proximity
        min(1.0, float(active_1)),      # 3: active_ghost_1_step
        min(1.0, float(active_2)),      # 4: active_ghost_2_steps
        active_danger,                  # 5: closest_active_ghost_danger
        second_active_danger,           # 6: second_active_ghost_danger
        eats_scared,                    # 7: eats_scared_ghost
        best_scared_prox,               # 8: scared_ghost_proximity
        eats_capsule,                   # 9: eats_capsule
        cap_prox,                       # 10: capsule_proximity_under_threat
        is_stop,                        # 11: is_stop
        dead_end_danger,                # 12: dead_end_danger
        safe_area,                      # 13: safe_reachable_area_r3
        escape_degree,                  # 14: escape_degree
        is_reverse,                     # 15: is_reverse_move
    ]