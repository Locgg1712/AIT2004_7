# The Pac-Man Projects — CS188 (Học phần AIT2004: Cơ sở Trí tuệ Nhân tạo)

Kho lưu trữ lời giải hoàn chỉnh cho 4 bài tập thực hành cốt lõi trong bộ dự án **The Pac-Man Projects (UC Berkeley CS188)**, bao phủ các hợp phần: **Search**, **Multi-Agent Search**, **Reinforcement Learning** và **Machine Learning**.

---

## 1. Tổng hợp Điểm Kiểm thử Tự động (`autograder.py`)

| Hợp phần | Thư mục | Tệp bài làm chính | Điểm đạt được | Chi tiết từng câu hỏi |
| :--- | :--- | :--- | :---: | :--- |
| **Project 1 — Search** | `search/` | `search.py`, `searchAgents.py` | **26 / 25** | Q1: 3/3, Q2: 3/3, Q3: 3/3, Q4: 3/3, Q5: 3/3, Q6: 3/3, Q7: 5/4, Q8: 3/3 |
| **Project 2 — Multi-Agent** | `multiagent/` | `multiAgents.py` | **25 / 25** | Q1: 4/4, Q2: 5/5, Q3: 5/5, Q4: 5/5, Q5: 6/6 |
| **Project 3 — Reinforcement Learning** | `reinforcement/` | `valueIterationAgents.py`, `qlearningAgents.py`, `analysis.py` | **26 / 25** | Q1: 4/4, Q2: 5/5, Q3: 5/5, Q4: 5/4, Q5: 2/2, Q6: 4/4, Q7: 1/1 |
| **Project 5 — Machine Learning** | `machinelearning/` | `models.py`, `losses.py`, `train.py` | **25 / 25** | Q1: 5/5, Q2: 5/5, Q3: 5/5, Q4: 5/5, Q5: 3/3, Q6: 2/2 *(Q7 Character-GPT: 0đ, Q8 AI Reflection: 1đ)* |
| **Tổng cộng** | **4 bài lab** | | **102 / 100** | Đạt tối đa trên toàn bộ 4 bộ `autograder.py` |

---

## 2. Nội dung Cốt lõi từng Hợp phần

- **Search (`search/`):** Tìm kiếm theo chiều sâu (DFS), chiều rộng (BFS), chi phí đồng nhất (UCS), tìm kiếm A*, giải bài toán Corners, tìm đường ăn toàn bộ thức ăn (FoodSearch) và ăn điểm gần nhất (ClosestDot).
- **Multi-Agent (`multiagent/`):** Tác tử phản xạ (Reflex Agent), tìm kiếm đối kháng Minimax, cắt tỉa Alpha-Beta, Expectimax và thiết kế hàm lượng giá trạng thái (`betterEvaluationFunction`).
- **Reinforcement Learning (`reinforcement/`):** Lặp giá trị (Value Iteration), Prioritized Sweeping trên MDP Gridworld, Tabular Q-Learning, khám phá $\varepsilon$-greedy và Approximate Q-Learning.
- **Machine Learning (`machinelearning/`):** Perceptron nhị phân (Q1), mạng MLP hồi quy $\sin(x)$ (Q2), mạng MLP phân loại chữ số viết tay MNIST (Q3), mạng hồi quy RNN nhận diện 5 ngôn ngữ (Q4), tích chập hai chiều vector hóa `Convolve` và CNN (Q5), cơ chế Causal Self-Attention (Q6) và khung `Character_GPT` (Q7).

---

## 3. Hướng dẫn Chạy Kiểm thử Tự động

```powershell
# Project 1: Search
cd search
python autograder.py --no-graphics

# Project 2: Multi-Agent
cd ..\multiagent
python autograder.py --no-graphics

# Project 3: Reinforcement Learning
cd ..\reinforcement
python autograder.py --no-graphics

# Project 5: Machine Learning (yêu cầu PyTorch)
cd ..\machinelearning
python autograder.py
```

---

## 4. Phần Mở rộng Project 5

- **Nhận dạng chữ số trong môi trường nhiễu (`experiments/exp_noise.py`):** Đánh giá trên 5.000 ảnh MNIST kiểm thử dưới 3 loại nhiễu (Gaussian, Muối tiêu, Che khuất cục bộ), so sánh `Q3-Clean`, `Q3-Clean + Median 3x3` và `Q3-NoiseAug` (đạt 98,04% ảnh sạch, 90,34% Gaussian $\sigma=0,5$, 91,08% Muối tiêu $p=0,30$ và 88,74% Che khuất $12\times 12$).
- **Kiểm thử ảnh vẽ tay từ MS Paint (`experiments/test_paint_digit.py`):** Tự động căn chỉnh miền dữ liệu chuẩn MNIST (đảo nền trắng sang đen, cắt khung bao, co giãn giữ tỉ lệ $20\times 20$, căn trọng tâm khối lượng vào $28\times 28$) và dự đoán trực tiếp bằng trọng số Q3 MLP và Q5 CNN đã lưu.
- **Tài liệu học & mô phỏng tương tác:** `PROJECT5_GUIDE.md` và `project5_interactive_guide.html`.
