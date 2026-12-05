# PAC-MAN EXTENDED BENCHMARK – CS188 (PROJECT 1, 2, 3, 5)

Bản mở rộng hoàn chỉnh cho bài tập lớn cuối kỳ CS188, tích hợp đủ **4 Project (1, 2, 3, 5)** vào cùng một đấu trường đa tầng (`15×15`, `30×30`, `45×45`) để đánh giá **Hiệu quả (Effectiveness)**, **Hiệu năng (Efficiency)**, **Khả năng mở rộng (Scalability)** và **Tổng quát hóa Zero-shot (Generalization)**.

## 1. Cấu trúc các file mới & nâng cấp

- `search.py`, `searchAgents.py`, `multiAgents.py`: **Giữ nguyên 100% mã gốc** (vẫn đạt 5/5 autograder q2/q3/q4).
- `extension/generate_layouts.py`: Sinh 3 họ bản đồ có seed cố định:
  - `ext_search_{10,20,30}_s{0,1,2}` (P1 Search)
  - `ext_multi_{10,20,30}_s{0,1,2}` (P2 Multi-Agent cổ điển)
  - `ext_arena_{15,30,45}_s{0,1,2}` (Đấu trường 2/4/6 ma + capsule cho cả 4 Project)
- `extension/features.py`: 12 đặc trưng BFS mê cung bất biến kích thước (`[0, 1]`).
- `extensionAgents.py`:
  - **Project 1:** `AStarReplanningAgent` (A* trực tuyến có né ma cục bộ).
  - **Project 2:** `MazeMinimaxAgent`, `MazeAlphaBetaAgent`, `MazeExpectimaxAgent`, `ArenaAlphaBetaAgent`, `ArenaExpectimaxAgent`.
- `rlAgents.py` (**Project 3**): `ApproximateQAgent` (Linear Approximate Q-Learning TD(0), train trên `ext_arena_15_s0/s1`).
- `mlAgents.py` (**Project 5**): `MLPPolicyAgent` (mạng nơ-ron MLP 2 tầng ẩn `12 -> 32 -> 16 -> 1` thuần NumPy, ReLU + Masked Softmax + Cross-Entropy + Backpropagation + Mini-batch SGD, học bắt chước Expectimax trên `15×15`).
- `extension/benchmark_arena.py`: Pipeline huấn luyện P3/P5 và đánh giá cả 4 Project trên `15×15`, `30×30`, `45×45`, tự tính **Generalization Gap**.
- `extension/plot_results.py`, `extension/visualize_layouts.py`, `extension/generate_report.py`, `extension/run_all.py`: Xuất CSV, biểu đồ PNG và tự cập nhật `BAO_CAO_MO_RONG.md`.
- `tests/test_extension.py`: 7 unit test tích hợp (bao gồm kiểm tra đạo hàm số cho Backpropagation của mạng MLP).

## 2. Cài đặt môi trường

Cần **Python 3.10+** và hai thư viện chuẩn khoa học dữ liệu:

```powershell
py -m pip install -r requirements-optional.txt
```

## 3. Hướng dẫn chạy

### Chạy kiểm thử toàn bộ (nên chạy đầu tiên)
```powershell
py -m unittest discover -s tests -v
py autograder.py -q q2 --no-graphics
py autograder.py -q q3 --no-graphics
py autograder.py -q q4 --no-graphics
```

### Chạy nhanh phần đấu trường 4 Project (1–2 phút)
```powershell
py -m extension.benchmark_arena --profile quick
py -m extension.plot_results
py -m extension.generate_report
```
*(Hoặc nhấn đúp `RUN_ARENA_QUICK.bat` trên Windows)*

### Chạy toàn bộ pipeline đầy đủ cho báo cáo cuối kỳ
```powershell
py -m extension.run_all --profile full
```
*(Hoặc nhấn đúp `RUN_ARENA_FULL.bat` trên Windows)*

### Chạy thử trực quan từng Agent trên `pacman.py`
```powershell
py pacman.py -l ext_arena_15 -p AStarReplanningAgent
py pacman.py -l ext_arena_15 -p ArenaExpectimaxAgent -a depth=1
py pacman.py -l ext_arena_30 -p ApproximateQAgent
py pacman.py -l ext_arena_30 -p MLPPolicyAgent
```
