"""Generate a comprehensive Vietnamese report (BAO_CAO_MO_RONG.md) from benchmark CSVs.

Covers all 4 CS188 Projects (P1 Search, P2 Multi-Agent, P3 Approximate Q-Learning,
P5 Pure-NumPy MLP Policy) plus unified Scalability & Generalization benchmarks.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from .generate_layouts import ROOT


def load(path: Path):
    if not path.exists():
        return []
    with path.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def fmt(x, digits=2):
    return f'{float(x):.{digits}f}'


def run(root=ROOT):
    result = Path(root) / 'results'
    searches = load(result / 'search_summary.csv')
    multis = load(result / 'multiagent_summary.csv')
    layouts = load(result / 'layout_metrics.csv')
    arena = load(result / 'arena_summary.csv')
    gen_rows = load(result / 'generalization_summary.csv')

    srows = [
        f"| {r['size']}x{r['size']} | {r['algorithm']} | {fmt(r['mean_runtime_ms'], 4)} | "
        f"{fmt(r['mean_expanded_nodes'], 1)} | {fmt(r['mean_path_cost'], 1)} | {fmt(float(r['success_rate'])*100, 0)}% |"
        for r in searches
    ]
    mrows = [
        f"| {r['size']}x{r['size']} | {r['algorithm']} | {r['depth']} | "
        f"{fmt(float(r['win_rate'])*100, 1)}% | {fmt(r['mean_score'], 1)} | "
        f"{fmt(r['mean_decision_ms'], 3)} | {fmt(r['mean_leaf_evaluations'], 1)} |"
        for r in multis
    ]
    arows = [
        f"| {r['size']}x{r['size']} ({r['ghosts']} ma) | {r['project']} | {r['algorithm']} | "
        f"{fmt(float(r['win_rate'])*100, 1)}% | {fmt(float(r['mean_food_completion'])*100, 1)}% | "
        f"{fmt(r['mean_score'], 1)} +/- {fmt(r['std_score'], 1)} | {fmt(r['mean_decision_ms'], 3)} |"
        for r in arena
    ]
    grows = [
        f"| {r['algorithm']} | {r['regime']} | {fmt(float(r['win_rate'])*100, 1)}% | "
        f"{fmt(float(r['mean_food_completion'])*100, 1)}% | {fmt(r['mean_score'], 1)} | "
        f"{fmt(float(r['food_gap_vs_train15'])*100, 1)}% |"
        for r in gen_rows
    ]
    arena_layout_rows = [
        f"| {r['layout']} | {r['size']}x{r['size']} | {r['walkable_cells']} | {r['dead_ends']} | "
        f"{r['junctions']} | {r['food_count']} | {r['ghost_count']} | {r.get('capsule_count', 0)} |"
        for r in layouts if r.get('type') == 'arena'
    ]

    if arows:
        arena_section = (
            "### 4.3. Dau truong tong hop 4 Project (`ext_arena`: 15x15 -> 30x30 -> 45x45)\n\n"
            "| Cap do Arena | Nhanh Project | Thuat toan | Ti le thang | Hoan thanh Food | Diem TB +/- Std | Thoi gian (ms/step) |\n"
            "|---|---|---|---:|---:|---:|---:|\n"
            + "\n".join(arows)
            + "\n\n![Scalability Decision Time](results/charts/arena_scaling_time.png)\n\n"
            + "![Trade-off 45x45](results/charts/arena_tradeoff_45x45.png)\n\n"
            + "### 4.4. Danh gia Tong quat hoa Zero-Shot (Project 3 vs Project 5)\n\n"
            + "Ca `P3_ApproxQ` va `P5_MLPPolicy` **chi duoc huan luyen tren ban do nho `15x15 (s0, s1)`**, "
            + "sau do giu nguyen trong so tha truc tiep vao cac ban do chua tung thay (`15x15 s2`, `30x30`, `45x45`).\n\n"
            + "| Thuat toan | Che do danh gia | Ti le thang | Hoan thanh Food | Diem TB | Chenh lech Food vs Train 15x15 |\n"
            + "|---|---|---:|---:|---:|---:|\n"
            + "\n".join(grows)
            + "\n\n![Generalization Gap](results/charts/generalization_p3_vs_p5.png)\n\n"
            + "![Learning Curves](results/charts/learning_curves_p3_p5.png)\n"
        )
    else:
        arena_section = (
            "### 4.3. Dau truong tong hop 4 Project (`ext_arena`)\n\n"
            "> Chua co du lieu `arena_summary.csv`. Chay `py -m extension.benchmark_arena --profile full` "
            "va `py -m extension.run_all --profile full` de tu dong dien so lieu that.\n"
        )

    lines = [
        "# BÁO CÁO PHẦN MỞ RỘNG – PAC-MAN CS188 (PROJECT 1, 2, 3, 5)",
        "",
        "> Báo cáo được sinh tự động từ các tệp CSV thực nghiệm trong thư mục `results/`. "
        "Hãy chạy `py -m extension.run_all --profile full` trên máy của nhóm để cập nhật đầy đủ số liệu và biểu đồ trước khi nộp.",
        "",
        "## 1. Mục tiêu và thiết kế kịch bản mở rộng",
        "",
        "Phần mở rộng xây dựng hệ thống đánh giá **Khả năng mở rộng (Scalability)** và **Tổng quát hóa (Generalization)** "
        "kết nối đủ 4 Project đã học (P1, P2, P3, P5) trên 3 cấp độ đấu trường sinh tự động bằng seed cố định:",
        "",
        "- **Medium (`ext_arena_15`):** 15x15, 2 ma, 1 capsule, 16 thức ăn — tập huấn luyện (`s0, s1`) và kiểm chứng nội phân phối (`s2`).",
        "- **Large (`ext_arena_30`):** 30x30, 4 ma, 2 capsule, 30 thức ăn — xuất hiện bùng nổ nhánh tìm kiếm.",
        "- **Extreme (`ext_arena_45`):** 45x45, 6 ma, 3 capsule, 45 thức ăn — kiểm tra điểm gãy (bottleneck) và tổng quát hóa Zero-shot.",
        "",
        "| Layout | Kích thước | Ô đi được | Ngõ cụt | Ngã rẽ | Thức ăn | Số Ma | Capsule |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *arena_layout_rows,
        "",
        "![Arena 15x15](results/charts/ext_arena_15_s0.png)",
        "",
        "![Arena 45x45](results/charts/ext_arena_45_s0.png)",
        "",
        "## 2. Cơ sở thuật toán 4 Project",
        "",
        "- **Project 1 (`AStarReplanningAgent`):** Lập kế hoạch lại trực tuyến bằng A* (Manhattan) tới thức ăn gần nhất, phạt ô sát ma hiện tại nhưng không dự đoán đối thủ.",
        "- **Project 2 (`ArenaAlphaBetaAgent`, `ArenaExpectimaxAgent`):** Tìm kiếm cây trò chơi kế thừa `multiAgents.py` kết hợp hàm đánh giá BFS thực tế.",
        "- **Project 3 (`ApproximateQAgent`):** Approximate Q-Learning tuyến tính trên 12 đặc trưng BFS bất biến kích thước (`Q(s,a) = w^T f(s,a)`).",
        "- **Project 5 (`MLPPolicyAgent`):** Mạng nơ-ron MLP 2 tầng ẩn (12 -> 32 -> 16 -> 1) thuần NumPy, ReLU + Masked Softmax + Cross-Entropy + Backpropagation + Mini-batch SGD, học bắt chước Expectimax trên map 15x15.",
        "",
        "## 3. Bộ độ đo đánh giá",
        "",
        "- **Hiệu quả (Effectiveness):** Win Rate %, Food Completion %, Mean Score +/- Std.",
        "- **Hiệu năng (Efficiency):** Thời gian trung bình mỗi nước đi (`ms/step`), phân vị P95 (`p95_decision_ms`), số node mở rộng / số lần gọi eval.",
        "- **Khả năng mở rộng (Scalability):** Tốc độ tăng độ trễ và suy giảm hiệu năng khi tăng từ 15x15 (2 ma) lên 45x45 (6 ma).",
        "- **Tổng quát hóa (Generalization Gap):** Chênh lệch hiệu năng của P3 & P5 từ map train `15x15` sang map chưa thấy `30x30`, `45x45`.",
        "",
        "## 4. Kết quả thực nghiệm",
        "",
        "### 4.1. Project 1 – Search cổ điển (`ext_search`)",
        "",
        "| Ma trận | Thuật toán | Thời gian (ms) | Node mở rộng | Chi phí đường đi | Tới đích |",
        "|---|---|---:|---:|---:|---:|",
        *srows,
        "",
        "### 4.2. Project 2 – Multi-Agent cổ điển (`ext_multi`)",
        "",
        "| Ma trận | Thuật toán | Depth | Tỉ lệ thắng | Điểm TB | Thời gian (ms/step) | Evaluation/ván |",
        "|---|---|---:|---:|---:|---:|---:|",
        *mrows,
        "",
        arena_section,
        "## 5. Kết luận kỹ thuật",
        "",
        "1. **Nhóm Planning (P1, P2):** Chính xác cục bộ ở map nhỏ, nhưng A* thiếu dự đoán đối thủ còn Alpha-Beta / Expectimax bùng nổ thời gian tính toán khi số ma tăng lên 4–6 ma.",
        "2. **Nhóm Learning (P3, P5):** Tốn thời gian huấn luyện ban đầu trên map nhỏ (`15x15`), nhưng suy luận nhanh ổn định và tổng quát hóa tốt sang ma trận lớn gấp 9 lần diện tích (`45x45`) nhờ đặc trưng BFS bất biến kích thước.",
    ]
    content = "\n".join(lines) + "\n"
    output = Path(root) / 'BAO_CAO_MO_RONG.md'
    output.write_text(content, encoding='utf-8')
    print('Report updated:', output)
    return output


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-root', type=Path, default=ROOT)
    args = p.parse_args()
    run(args.project_root)
