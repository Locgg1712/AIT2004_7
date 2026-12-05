"""Render readable preview PNGs from actual .lay files (requires matplotlib)."""
from __future__ import annotations

from pathlib import Path
from .generate_layouts import ARENA_SIZES, LAYOUT_DIR, ROOT, SIZES


def _render_one(name: str, output: Path, colors: dict):
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb

    path = LAYOUT_DIR / (name + '.lay')
    if not path.exists():
        return None
    rows = [list(row) for row in path.read_text(encoding='utf-8').splitlines()]
    pixels = [[to_rgb(colors.get(c, colors[' '])) for c in row] for row in rows]
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(pixels, interpolation='nearest', aspect='equal')
    ax.set_title(f'{name} – actual Pac-Man layout')
    ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    target = output / (name + '.png')
    fig.savefig(target, dpi=140)
    plt.close(fig)
    return target


def run(sizes=SIZES, arena_sizes=ARENA_SIZES, kinds=('search', 'multi'), seed=0):
    try:
        import matplotlib
        matplotlib.use('Agg')
    except ImportError:
        print('matplotlib not installed; skipping layout preview images')
        return []
    colors = {
        '%': '#243d7d',
        ' ': '#101826',
        '.': '#dcb758',
        'o': '#38d9a9',
        'P': '#ffda44',
        'G': '#e95262',
    }
    output = ROOT / 'results' / 'charts'
    output.mkdir(parents=True, exist_ok=True)
    out = []
    for size in sizes:
        for kind in kinds:
            res = _render_one(f'ext_{kind}_{size}_s{seed}', output, colors)
            if res:
                out.append(res)
    for size in arena_sizes:
        res = _render_one(f'ext_arena_{size}_s{seed}', output, colors)
        if res:
            out.append(res)
    print(f'Generated {len(out)} maze preview PNG files')
    return out


if __name__ == '__main__':
    run()
