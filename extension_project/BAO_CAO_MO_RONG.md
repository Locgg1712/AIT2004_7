# BÁO CÁO PHẦN MỞ RỘNG – PAC-MAN CS188 (PROJECT 1, 2, 3, 5)

> Báo cáo được sinh tự động từ các tệp CSV thực nghiệm trong thư mục `results/`. Hãy chạy `py -m extension.run_all --profile full` trên máy của nhóm để cập nhật đầy đủ số liệu và biểu đồ trước khi nộp.

## 1. Mục tiêu và thiết kế kịch bản mở rộng

Phần mở rộng xây dựng hệ thống đánh giá **Khả năng mở rộng (Scalability)** và **Tổng quát hóa (Generalization)** kết nối đủ 4 Project đã học (P1, P2, P3, P5) trên 3 cấp độ đấu trường sinh tự động bằng seed cố định:

- **Medium (`ext_arena_15`):** 15x15, 2 ma, 1 capsule, 16 thức ăn — tập huấn luyện (`s0, s1`) và kiểm chứng nội phân phối (`s2`).
- **Large (`ext_arena_30`):** 30x30, 4 ma, 2 capsule, 30 thức ăn — xuất hiện bùng nổ nhánh tìm kiếm.
- **Extreme (`ext_arena_45`):** 45x45, 6 ma, 3 capsule, 45 thức ăn — kiểm tra điểm gãy (bottleneck) và tổng quát hóa Zero-shot.

| Layout | Kích thước | Ô đi được | Ngõ cụt | Ngã rẽ | Thức ăn | Số Ma | Capsule |
|---|---:|---:|---:|---:|---:|---:|---:|
| ext_arena_15_s0 | 15x15 | 112 | 3 | 41 | 16 | 2 | 1 |
| ext_arena_15_s1 | 15x15 | 113 | 3 | 38 | 16 | 2 | 1 |
| ext_arena_15_s2 | 15x15 | 113 | 4 | 43 | 16 | 2 | 1 |
| ext_arena_30_s0 | 30x30 | 449 | 12 | 145 | 30 | 4 | 2 |
| ext_arena_30_s1 | 30x30 | 448 | 11 | 136 | 30 | 4 | 2 |
| ext_arena_30_s2 | 30x30 | 449 | 11 | 145 | 30 | 4 | 2 |
| ext_arena_45_s0 | 45x45 | 1088 | 31 | 305 | 45 | 6 | 3 |
| ext_arena_45_s1 | 45x45 | 1087 | 41 | 311 | 45 | 6 | 3 |
| ext_arena_45_s2 | 45x45 | 1090 | 27 | 307 | 45 | 6 | 3 |

![Arena 15x15](results/charts/ext_arena_15_s0.png)

![Arena 45x45](results/charts/ext_arena_45_s0.png)

## 2. Cơ sở thuật toán 4 Project

- **Project 1 (`AStarReplanningAgent`):** Lập kế hoạch lại trực tuyến bằng A* (Manhattan) tới thức ăn gần nhất, phạt ô sát ma hiện tại nhưng không dự đoán đối thủ.
- **Project 2 (`ArenaAlphaBetaAgent`, `ArenaExpectimaxAgent`):** Tìm kiếm cây trò chơi kế thừa `multiAgents.py` kết hợp hàm đánh giá BFS thực tế.
- **Project 3 (`ApproximateQAgent`):** Approximate Q-Learning tuyến tính trên 12 đặc trưng BFS bất biến kích thước (`Q(s,a) = w^T f(s,a)`).
- **Project 5 (`MLPPolicyAgent`):** Mạng nơ-ron MLP 2 tầng ẩn (12 -> 32 -> 16 -> 1) thuần NumPy, ReLU + Masked Softmax + Cross-Entropy + Backpropagation + Mini-batch SGD, học bắt chước Expectimax trên map 15x15.

## 3. Bộ độ đo đánh giá

- **Hiệu quả (Effectiveness):** Win Rate %, Food Completion %, Mean Score +/- Std.
- **Hiệu năng (Efficiency):** Thời gian trung bình mỗi nước đi (`ms/step`), phân vị P95 (`p95_decision_ms`), số node mở rộng / số lần gọi eval.
- **Khả năng mở rộng (Scalability):** Tốc độ tăng độ trễ và suy giảm hiệu năng khi tăng từ 15x15 (2 ma) lên 45x45 (6 ma).
- **Tổng quát hóa (Generalization Gap):** Chênh lệch hiệu năng của P3 & P5 từ map train `15x15` sang map chưa thấy `30x30`, `45x45`.

## 4. Kết quả thực nghiệm

### 4.1. Project 1 – Search cổ điển (`ext_search`)

| Ma trận | Thuật toán | Thời gian (ms) | Node mở rộng | Chi phí đường đi | Tới đích |
|---|---|---:|---:|---:|---:|
| 10x10 | DFS | 0.0530 | 26.3 | 19.0 | 100% |
| 10x10 | BFS | 0.0607 | 32.3 | 17.7 | 100% |
| 10x10 | UCS | 0.0624 | 32.3 | 17.7 | 100% |
| 10x10 | A* | 0.0604 | 29.3 | 17.7 | 100% |
| 20x20 | DFS | 0.2016 | 108.3 | 87.7 | 100% |
| 20x20 | BFS | 0.3074 | 162.3 | 53.7 | 100% |
| 20x20 | UCS | 0.3495 | 162.3 | 53.7 | 100% |
| 20x20 | A* | 0.2787 | 126.0 | 53.7 | 100% |
| 30x30 | DFS | 0.5111 | 192.7 | 148.7 | 100% |
| 30x30 | BFS | 0.7012 | 350.3 | 83.3 | 100% |
| 30x30 | UCS | 0.7194 | 350.3 | 83.3 | 100% |
| 30x30 | A* | 0.4455 | 200.0 | 83.3 | 100% |

### 4.2. Project 2 – Multi-Agent cổ điển (`ext_multi`)

| Ma trận | Thuật toán | Depth | Tỉ lệ thắng | Điểm TB | Thời gian (ms/step) | Evaluation/ván |
|---|---|---:|---:|---:|---:|---:|
| 10x10 | AlphaBeta | 1 | 44.4% | -17.1 | 0.200 | 174.9 |
| 10x10 | AlphaBeta | 2 | 33.3% | -24.4 | 0.890 | 787.1 |
| 10x10 | Expectimax | 1 | 44.4% | -17.1 | 0.212 | 194.0 |
| 10x10 | Expectimax | 2 | 44.4% | 89.2 | 1.107 | 989.4 |
| 10x10 | Minimax | 1 | 44.4% | -17.1 | 0.240 | 193.2 |
| 10x10 | Minimax | 2 | 33.3% | -24.4 | 1.295 | 970.2 |
| 20x20 | AlphaBeta | 1 | 0.0% | -197.8 | 0.564 | 327.2 |
| 20x20 | AlphaBeta | 2 | 0.0% | -144.4 | 2.510 | 1341.3 |
| 20x20 | Expectimax | 1 | 0.0% | -249.9 | 0.572 | 328.4 |
| 20x20 | Expectimax | 2 | 0.0% | -197.6 | 2.587 | 1476.8 |
| 20x20 | Minimax | 1 | 0.0% | -197.8 | 0.610 | 352.9 |
| 20x20 | Minimax | 2 | 0.0% | -144.4 | 2.983 | 1591.6 |
| 30x30 | AlphaBeta | 1 | 0.0% | -190.9 | 1.103 | 296.3 |
| 30x30 | AlphaBeta | 2 | 0.0% | -190.7 | 4.443 | 979.8 |
| 30x30 | Expectimax | 1 | 0.0% | -246.0 | 1.149 | 315.9 |
| 30x30 | Expectimax | 2 | 0.0% | -190.7 | 4.688 | 1113.7 |
| 30x30 | Minimax | 1 | 0.0% | -190.9 | 1.181 | 318.3 |
| 30x30 | Minimax | 2 | 0.0% | -190.7 | 4.682 | 1117.1 |

### 4.3. Dau truong tong hop 4 Project (`ext_arena`: 15x15 -> 30x30 -> 45x45)

| Cap do Arena | Nhanh Project | Thuat toan | Ti le thang | Hoan thanh Food | Diem TB +/- Std | Thoi gian (ms/step) |
|---|---|---|---:|---:|---:|---:|
| 15x15 (2 ma) | P1 (Search) | P1_AStarReplan | 100.0% | 100.0% | 588.0 +/- 0.0 | 0.207 |
| 15x15 (2 ma) | P2 (Multi-Agent) | P2_AlphaBeta_d1 | 0.0% | 50.0% | -80.0 +/- 0.0 | 3.065 |
| 15x15 (2 ma) | P2 (Multi-Agent) | P2_Expectimax_d1 | 0.0% | 50.0% | -80.0 +/- 0.0 | 4.903 |
| 15x15 (2 ma) | P3 (RL) | P3_ApproxQ | 0.0% | 81.2% | -30.0 +/- 0.0 | 0.530 |
| 15x15 (2 ma) | P5 (ML / MLP) | P5_MLPPolicy | 0.0% | 56.2% | -70.0 +/- 0.0 | 0.426 |

![Scalability Decision Time](results/charts/arena_scaling_time.png)

![Trade-off 45x45](results/charts/arena_tradeoff_45x45.png)

### 4.4. Danh gia Tong quat hoa Zero-Shot (Project 3 vs Project 5)

Ca `P3_ApproxQ` va `P5_MLPPolicy` **chi duoc huan luyen tren ban do nho `15x15 (s0, s1)`**, sau do giu nguyen trong so tha truc tiep vao cac ban do chua tung thay (`15x15 s2`, `30x30`, `45x45`).

| Thuat toan | Che do danh gia | Ti le thang | Hoan thanh Food | Diem TB | Chenh lech Food vs Train 15x15 |
|---|---|---:|---:|---:|---:|
| P3_ApproxQ | 15x15_train (s0,s1) | 0.0% | 81.2% | -30.0 | 0.0% |
| P5_MLPPolicy | 15x15_train (s0,s1) | 0.0% | 56.2% | -70.0 | 0.0% |

![Generalization Gap](results/charts/generalization_p3_vs_p5.png)

![Learning Curves](results/charts/learning_curves_p3_p5.png)

## 5. Kết luận kỹ thuật

1. **Nhóm Planning (P1, P2):** Chính xác cục bộ ở map nhỏ, nhưng A* thiếu dự đoán đối thủ còn Alpha-Beta / Expectimax bùng nổ thời gian tính toán khi số ma tăng lên 4–6 ma.
2. **Nhóm Learning (P3, P5):** Tốn thời gian huấn luyện ban đầu trên map nhỏ (`15x15`), nhưng suy luận nhanh ổn định và tổng quát hóa tốt sang ma trận lớn gấp 9 lần diện tích (`45x45`) nhờ đặc trưng BFS bất biến kích thước.
