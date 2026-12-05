"""Create deterministic, solvable Pac-Man mazes and scalable multi-tier arenas.

Only Python standard library is needed. Run from the project root:
    python -m extension.generate_layouts

Generates three families of layouts (all valid .lay files for Berkeley pacman.py):
1. ext_search_{10,20,30}_s{0,1,2}: Single-goal mazes for P1 Search benchmarks.
2. ext_multi_{10,20,30}_s{0,1,2}: Classic 1-ghost mazes for P2 evaluation comparisons.
3. ext_arena_{15,30,45}_s{0,1,2}: Scalable multi-tier arenas (2, 4, 6 ghosts + capsules)
   for unified P1, P2, P3, and P5 benchmarking & generalization testing.
"""
from __future__ import annotations

import argparse
import csv
from collections import deque
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[1]
LAYOUT_DIR = ROOT / "layouts"
SIZES = (10, 20, 30)
ARENA_SIZES = (15, 30, 45)
SEEDS = (0, 1, 2)
DIRECTIONS = ((0, 1), (0, -1), (1, 0), (-1, 0))

ARENA_SPECS = {
    15: {"ghosts": 2, "capsules": 1, "foods": 16, "loop_rate": 0.28, "min_ghost_dist": 6},
    30: {"ghosts": 4, "capsules": 2, "foods": 30, "loop_rate": 0.22, "min_ghost_dist": 9},
    45: {"ghosts": 6, "capsules": 3, "foods": 45, "loop_rate": 0.18, "min_ghost_dist": 12},
}


def reachable_distances(grid: list[list[str]], start: tuple[int, int]):
    """BFS over all non-wall squares (coordinates are column, row)."""
    height, width = len(grid), len(grid[0])
    distances = {start: 0}
    queue = deque([start])
    while queue:
        x, y = queue.popleft()
        for dx, dy in DIRECTIONS:
            nxt = x + dx, y + dy
            nx, ny = nxt
            if 0 <= nx < width and 0 <= ny < height and grid[ny][nx] != '%' and nxt not in distances:
                distances[nxt] = distances[(x, y)] + 1
                queue.append(nxt)
    return distances


def compute_layout_greedy_tour(lay) -> int:
    """Estimate a deterministic food-collection tour for a loaded layout.

    The tour repeatedly visits the closest remaining food using BFS distances.
    It is intentionally a lower-cost planning estimate, not a game simulation.
    """
    walls = lay.walls
    current = next(pos for is_pacman, pos in lay.agentPositions if is_pacman)
    remaining = {tuple(map(int, pos)) for pos in lay.food.asList()}
    total = 0
    while remaining:
        distances = reachable_distances(
            [['%' if walls[x][y] else ' ' for x in range(walls.width)]
             for y in range(walls.height)],
            current,
        )
        target = min(remaining, key=lambda pos: (distances.get(pos, float('inf')), pos[1], pos[0]))
        distance = distances.get(target)
        if distance is None:
            raise ValueError(f'Food at {target} is unreachable from {current}')
        total += distance
        current = target
        remaining.remove(target)
    return total


def compute_layout_move_cap(lay, multiplier: float = 3.0, min_moves: int = 0) -> int:
    """Return a dynamic episode cap derived from the layout's greedy tour."""
    if multiplier <= 0:
        raise ValueError('multiplier must be positive')
    tour = compute_layout_greedy_tour(lay)
    return max(int(min_moves), int(tour * multiplier + 0.999999))


def make_scale(size: int, seed: int):
    """Build a controlled-scaling arena with fixed game-object counts."""
    grid, _ = make_arena(size, seed)
    counts = {'G': 0, '.': 0, 'o': 0}
    for y, row in enumerate(grid):
        for x, cell in enumerate(row):
            if cell not in counts:
                continue
            counts[cell] += 1
            limit = {'G': 2, '.': 16, 'o': 1}[cell]
            if counts[cell] > limit:
                grid[y][x] = ' '
    return grid, {
        'ghosts': 2,
        'foods': 16,
        'capsules': 1,
    }


def build_maze(size: int, seed: int, loop_rate_override: float | None = None, seed_offset: int = 0):
    """Randomized DFS spanning maze plus controlled extra connections (loops)."""
    if size < 8:
        raise ValueError('size must be at least 8')
    rng = random.Random(20261130 + seed_offset + 137 * size + 7919 * seed)
    grid = [['%' for _ in range(size)] for _ in range(size)]
    current = (1, 1)
    seen = {current}
    stack = [current]
    grid[1][1] = ' '
    while stack:
        x, y = stack[-1]
        neighbors = []
        for dx, dy in DIRECTIONS:
            nx, ny = x + 2 * dx, y + 2 * dy
            if 1 <= nx < size - 1 and 1 <= ny < size - 1 and (nx, ny) not in seen:
                neighbors.append((nx, ny))
        if neighbors:
            nx, ny = rng.choice(neighbors)
            grid[(y + ny) // 2][(x + nx) // 2] = ' '
            grid[ny][nx] = ' '
            seen.add((nx, ny))
            stack.append((nx, ny))
        else:
            stack.pop()

    candidates = []
    for y in range(1, size - 1):
        for x in range(1, size - 1):
            if grid[y][x] != '%':
                continue
            if (grid[y][x - 1] == ' ' and grid[y][x + 1] == ' ') or (
                    grid[y - 1][x] == ' ' and grid[y + 1][x] == ' '):
                candidates.append((x, y))
    rng.shuffle(candidates)
    if loop_rate_override is not None:
        loop_rate = loop_rate_override
    else:
        loop_rate = {10: 0.16, 20: 0.09, 30: 0.06}.get(size, 0.07)
    for x, y in candidates[:max(1, int(len(candidates) * loop_rate))]:
        grid[y][x] = ' '

    grid[size - 2][1] = ' '
    if grid[size - 3][1] == '%' and grid[size - 2][2] == '%':
        grid[size - 2][2] = ' '
    return grid


def make_search(grid):
    copied = [row.copy() for row in grid]
    goal = (1, len(grid) - 2)
    dist = reachable_distances(copied, goal)
    start = max(dist, key=lambda p: (dist[p], p[0], p[1]))
    copied[goal[1]][goal[0]] = '.'
    copied[start[1]][start[0]] = 'P'
    return copied, {'shortest_path': dist[start], 'start': start, 'goal': goal, 'ghosts': 0, 'capsules': 0}


def make_multi(grid, seed):
    copied = [row.copy() for row in grid]
    distances = reachable_distances(copied, (1, 1))
    start = max(distances, key=lambda p: (distances[p], p[0], p[1]))
    from_start = reachable_distances(copied, start)
    candidates = [p for p in from_start if p != start]
    ghost_target = max(5, min(12, len(from_start) // 15))
    ghost = min(candidates, key=lambda p: (abs(from_start[p] - ghost_target), p[1], p[0]))
    count = {10: 4, 20: 6, 30: 8}.get(len(grid), 6)
    eligible = [p for p in candidates if p != ghost and from_start[p] >= 2]
    eligible.sort(key=lambda p: (from_start[p], p[1], p[0]))
    chosen = []
    if eligible:
        for i in range(count):
            index = round((len(eligible) - 1) * ((i + 1) / (count + 1)))
            p = eligible[index]
            if p not in chosen:
                chosen.append(p)
    if not chosen:
        raise ValueError('not enough reachable squares for food')
    for x, y in chosen:
        copied[y][x] = '.'
    copied[ghost[1]][ghost[0]] = 'G'
    copied[start[1]][start[0]] = 'P'
    return copied, {
        'start': start, 'ghost': ghost, 'foods': len(chosen),
        'ghosts': 1, 'capsules': 0, 'ghost_distance': from_start[ghost]
    }


def make_arena(size: int, seed: int):
    """Build a multi-ghost, capsule-enabled scalable arena for P1/P2/P3/P5."""
    spec = ARENA_SPECS.get(size, {
        "ghosts": max(2, size // 8),
        "capsules": max(1, size // 15),
        "foods": max(12, size),
        "loop_rate": 0.20,
        "min_ghost_dist": max(6, size // 4),
    })
    grid = build_maze(size, seed, loop_rate_override=spec["loop_rate"], seed_offset=55555)
    rng = random.Random(20261204 + 313 * size + 4999 * seed)

    all_open = reachable_distances(grid, (1, 1))
    center = (size // 2, size // 2)

    def cell_degree(p):
        x, y = p
        return sum((x + dx, y + dy) in all_open for dx, dy in DIRECTIONS)

    open_cells = sorted(all_open.keys())
    start = min(
        open_cells,
        key=lambda p: (0 if cell_degree(p) >= 2 else 1, abs(p[0] - center[0]) + abs(p[1] - center[1]), p[1], p[0])
    )
    from_start = reachable_distances(grid, start)

    ghost_pool = [p for p, d in from_start.items() if d >= spec["min_ghost_dist"]]
    if len(ghost_pool) < spec["ghosts"]:
        ghost_pool = [p for p, d in sorted(from_start.items(), key=lambda kv: -kv[1]) if p != start]
    rng.shuffle(ghost_pool)

    ghosts = []
    ghost_pool.sort(key=lambda p: (-from_start[p], p[1], p[0]))
    if ghost_pool:
        ghosts.append(ghost_pool[0])
        while len(ghosts) < spec["ghosts"]:
            remaining = [p for p in ghost_pool if p not in ghosts]
            if not remaining:
                break
            nxt = max(
                remaining,
                key=lambda p: (min(abs(p[0] - g[0]) + abs(p[1] - g[1]) for g in ghosts), from_start[p])
            )
            ghosts.append(nxt)

    occupied = {start} | set(ghosts)

    max_d = max(from_start.values()) if from_start else 1
    cap_candidates = [
        p for p, d in from_start.items()
        if p not in occupied and max(3, spec["min_ghost_dist"] // 2) <= d <= max_d * 0.75
    ]
    if len(cap_candidates) < spec["capsules"]:
        cap_candidates = [p for p in from_start if p not in occupied]
    rng.shuffle(cap_candidates)
    capsules = []
    for _ in range(spec["capsules"]):
        rem = [p for p in cap_candidates if p not in occupied]
        if not rem:
            break
        if not capsules:
            c = rem[0]
        else:
            c = max(rem, key=lambda p: min(abs(p[0] - q[0]) + abs(p[1] - q[1]) for q in capsules))
        capsules.append(c)
        occupied.add(c)

    food_candidates = [p for p in from_start if p not in occupied and from_start[p] >= 1]
    food_candidates.sort(key=lambda p: (from_start[p], p[1], p[0]))
    target_foods = min(spec["foods"], len(food_candidates))
    chosen_food = []
    if food_candidates:
        for i in range(target_foods):
            idx = min(len(food_candidates) - 1, int(round((len(food_candidates) - 1) * ((i + 0.5) / target_foods))))
            p = food_candidates[idx]
            if p not in occupied:
                chosen_food.append(p)
                occupied.add(p)
        for p in food_candidates:
            if len(chosen_food) >= target_foods:
                break
            if p not in occupied:
                chosen_food.append(p)
                occupied.add(p)

    copied = [row.copy() for row in grid]
    for x, y in chosen_food:
        copied[y][x] = '.'
    for x, y in capsules:
        copied[y][x] = 'o'
    for x, y in ghosts:
        copied[y][x] = 'G'
    copied[start[1]][start[0]] = 'P'

    min_g_dist = min(from_start[g] for g in ghosts) if ghosts else 0
    return copied, {
        'start': start,
        'foods': len(chosen_food),
        'ghosts': len(ghosts),
        'capsules': len(capsules),
        'ghost_distance': min_g_dist,
    }


def validate_grid(grid, kind):
    size = len(grid)
    assert all(len(row) == size for row in grid), 'non-square/uneven board'
    assert all(x == '%' for x in grid[0] + grid[-1]), 'missing top or bottom walls'
    assert all(row[0] == row[-1] == '%' for row in grid), 'missing side walls'
    flat = ''.join(''.join(row) for row in grid)
    assert flat.count('P') == 1, 'needs exactly one Pac-Man'
    assert flat.count('.') >= 1, 'needs food'
    if kind == 'search':
        assert flat.count('G') == 0, 'search layout must have 0 ghosts'
    elif kind == 'multi':
        assert flat.count('G') == 1, 'multi layout must have 1 ghost'
    elif kind == 'arena':
        assert flat.count('G') >= 2, 'arena layout must have >= 2 ghosts'
        assert flat.count('o') >= 1, 'arena layout must have >= 1 capsule'
    pos = next((x, y) for y, row in enumerate(grid) for x, c in enumerate(row) if c == 'P')
    distances = reachable_distances(grid, pos)
    targets = [(x, y) for y, row in enumerate(grid) for x, c in enumerate(row) if c in '.Go']
    assert all(t in distances for t in targets), 'unreachable target'
    return distances


def describe_grid(grid, size, seed, kind, info):
    distances = validate_grid(grid, kind)
    open_count = sum(c != '%' for row in grid for c in row)
    degree = {}
    for x, y in distances:
        degree[(x, y)] = sum((x + dx, y + dy) in distances for dx, dy in DIRECTIONS)
    return {
        'layout': f'ext_{kind}_{size}_s{seed}', 'type': kind, 'size': size, 'seed': seed,
        'width': size, 'height': size, 'walkable_cells': open_count,
        'wall_density': round(1 - open_count / size ** 2, 4),
        'dead_ends': sum(d == 1 for d in degree.values()),
        'junctions': sum(d >= 3 for d in degree.values()),
        'reachable_cells': len(distances),
        'bfs_path_to_goal': info.get('shortest_path', ''),
        'food_count': info.get('foods', 1),
        'ghost_count': info.get('ghosts', int(kind == 'multi')),
        'capsule_count': info.get('capsules', 0),
        'ghost_distance': info.get('ghost_distance', ''),
    }


def generate(output=LAYOUT_DIR, sizes=SIZES, seeds=SEEDS, arena_sizes=ARENA_SIZES):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    alias_count = 0

    for size in sizes:
        for seed in seeds:
            walls = build_maze(size, seed)
            for kind, builder in [('search', lambda g: make_search(g)),
                                  ('multi', lambda g: make_multi(g, seed))]:
                grid, info = builder(walls)
                row = describe_grid(grid, size, seed, kind, info)
                rows.append(row)
                file = output / (row['layout'] + '.lay')
                file.write_text('\n'.join(''.join(line) for line in grid) + '\n', encoding='utf-8')
                if seed == 0:
                    alias = output / f'ext_{kind}_{size}.lay'
                    alias.write_text(file.read_text(encoding='utf-8'), encoding='utf-8')
                    alias_count += 1

    for size in arena_sizes:
        for seed in seeds:
            grid, info = make_arena(size, seed)
            row = describe_grid(grid, size, seed, 'arena', info)
            rows.append(row)
            file = output / (row['layout'] + '.lay')
            file.write_text('\n'.join(''.join(line) for line in grid) + '\n', encoding='utf-8')
            if seed == 0:
                alias = output / f'ext_arena_{size}.lay'
                alias.write_text(file.read_text(encoding='utf-8'), encoding='utf-8')
                alias_count += 1

            scale_grid, scale_info = make_scale(size, seed)
            scale_row = describe_grid(scale_grid, size, seed, 'arena', scale_info)
            scale_row['layout'] = f'ext_scale_{size}_s{seed}'
            scale_row['type'] = 'scale'
            rows.append(scale_row)
            scale_file = output / (scale_row['layout'] + '.lay')
            scale_file.write_text('\n'.join(''.join(line) for line in scale_grid) + '\n', encoding='utf-8')
            if seed == 0:
                alias = output / f'ext_scale_{size}.lay'
                alias.write_text(scale_file.read_text(encoding='utf-8'), encoding='utf-8')
                alias_count += 1

    metadata = output.parent / 'results' / 'layout_metrics.csv'
    metadata.parent.mkdir(parents=True, exist_ok=True)
    with metadata.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'Created {len(rows)} layouts + {alias_count} aliases in {output}')
    print(f'Metadata: {metadata}')
    return rows


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--sizes', type=int, nargs='+', default=SIZES)
    ap.add_argument('--arena-sizes', type=int, nargs='+', default=ARENA_SIZES)
    ap.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    ap.add_argument('--output', type=Path, default=LAYOUT_DIR)
    args = ap.parse_args()
    generate(args.output, args.sizes, args.seeds, args.arena_sizes)
