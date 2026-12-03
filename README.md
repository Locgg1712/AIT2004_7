# Project 5: Machine Learning & Deep Learning (CS188 — AIT2004)

Nhánh `project5` chứa trọn bộ lời giải đạt **25 / 25 điểm** (`autograder.py`) cho hợp phần **Machine Learning** của bộ dự án **The Pac-Man Projects (UC Berkeley CS188)**, cùng **2 phần mở rộng thực tế** (nhận dạng chữ số trong môi trường nhiễu và kiểm thử ảnh vẽ tay từ MS Paint) và bộ tài liệu tự học trực quan.

---

## 1. Những Kiến thức Project 5 Giảng dạy (Q1 – Q8)

Project 5 đi theo đúng tiến trình phát triển của Mạng Nơ-ron và Học sâu trên nền tảng **PyTorch**:

| Câu | Chủ đề & Kiến trúc | Tệp cài đặt | Điểm | Kiến thức cốt lõi |
| :---: | :--- | :--- | :---: | :--- |
| **Q1** | **Perceptron nhị phân** (`PerceptronModel`) | `models.py`, `train.py` | **5/5** | Phân lớp tuyến tính $w^\top x \ge 0$, quy tắc cập nhật $w \leftarrow w + y\cdot x$ trong `with no_grad():`, định lý hội tụ trên dữ liệu khả tách tuyến tính. |
| **Q2** | **MLP Hồi quy $\sin(x)$** (`RegressionModel`) | `models.py`, `losses.py`, `train.py` | **5/5** | Định lý xấp xỉ phổ quát với ReLU (`1 → 128 → 128 → 1`, không đặt ReLU ở lớp ra), hàm mất mát `mse_loss`, tối ưu hóa `Adam`. |
| **Q3** | **MLP Phân loại MNIST** (`DigitClassificationModel`) | `models.py`, `losses.py`, `train.py` | **5/5** | Kiến trúc hình phễu `784 → 256 → 128 → 10` (235.146 tham số), xuất raw logits cho `cross_entropy`, dừng sớm (Early Stopping) đạt **97,84%** test accuracy. |
| **Q4** | **RNN Nhận diện ngôn ngữ** (`LanguageIDModel`) | `models.py`, `losses.py`, `train.py` | **5/5** | Chia sẻ trọng số theo thời gian $h_t = \text{ReLU}(W_x x_t + W_h h_{t-1} + b)$ trên 5 ngôn ngữ (47 ký tự), hoán vị trục `movedim(batch['x'], 1, 0)` từ `(B,L,47)` sang `(L,B,47)`. |
| **Q5** | **Tích chập 2D & CNN** (`Convolve`, `DigitConvolutionalModel`) | `models.py`, `losses.py`, `train.py` | **3/3** | Tích chập 2D không padding ($H_{\text{out}} = H - k_h + 1$), tối ưu đảo vòng lặp theo trục bộ lọc $(k_h, k_w)$ để vector hóa C++/SIMD; đạt **98,00%** trên tập test nhỏ. |
| **Q6** | **Causal Self-Attention** (`Attention`) | `models.py` | **2/2** | Scaled Dot-Product Attention $\text{Softmax}(QK^\top / \sqrt{C} + M_{\text{causal}})V$, đăng ký mặt nạ tam giác dưới qua `register_buffer` che token tương lai bằng $-\infty$. |
| **Q7** | **Character-GPT** (`Transformer_Block`, `Character_GPT`) | `gpt_model.py`, `chargpt.py` | **0** | Lắp 6 khối Transformer (Attention + Residual + LayerNorm + Linear/ReLU) và sinh văn bản tự hồi quy bằng `generate()` với `torch.multinomial`. |
| **Q8** | **AI Usage Reflection & Collaborators** | Gradescope | **1/1** | Khai báo trung thực việc sử dụng công cụ AI hỗ trợ (Google Gemini) và thành viên nhóm. |

---

## 2. Hai Phần Mở rộng Thực tế (`experiments/`)

### 2.1. Nhận dạng chữ số trong môi trường nhiễu (`experiments/exp_noise.py`)
Đánh giá độ bền của mô hình Q3 (`DigitClassificationModel`) trên toàn bộ **5.000 ảnh kiểm thử MNIST** dưới 3 hàm tạo nhiễu viết bằng `numpy.random.default_rng`:
- **Nhiễu Gaussian (`add_gaussian_noise`):** Dùng `rng.normal(0.0, sigma, size=imgs.shape)` cộng vào ảnh rồi cắt về `[0, 1]` bằng `np.clip` ($\sigma \in \{0.1, 0.2, 0.3, 0.4, 0.5\}$).
- **Nhiễu Muối tiêu (`add_salt_pepper_noise`):** Dùng `rng.random(imgs.shape)` đặt các điểm ảnh $< p/2$ thành `0.0` (tiêu) và $[p/2, p)$ thành `1.0` (muối) ($p \in \{0.05, 0.10, 0.20, 0.30\}$).
- **Che khuất cục bộ (`add_occlusion`):** Dùng `rng.integers` chọn ngẫu nhiên góc trên-trái và xóa đen (`= 0.0`) một ô vuông $k\times k$ ($k \in \{4, 8, 12\}$).

**Kết quả thực nghiệm đối chứng (`experiments/results/noise_robustness.csv`):**

| Môi trường kiểm thử | `Q3-Clean` (Baseline) | `Q3-Clean + Median 3×3` | `Q3-NoiseAug` (Data Augmentation) |
| :--- | :---: | :---: | :---: |
| Ảnh sạch (MNIST test) | 97,84% | 96,96% (-0,88 đ%) | **98,04%** (+0,20 đ%) |
| Gaussian ($\sigma = 0,5$) | 45,68% | 75,56% (+29,88 đ%) | **90,34%** (+44,66 đ%) |
| Muối tiêu ($p = 0,30$) | 53,94% | **92,22%** (+38,28 đ%) | 91,08% (+37,14 đ%) |
| Che khuất cục bộ ($12\times 12$) | 63,32% | 57,48% (-5,84 đ%) | **88,74%** (+25,42 đ%) |

### 2.2. Kiểm thử ảnh chữ số viết tay từ MS Paint (`experiments/test_paint_digit.py`)
Lưu sẵn 3 trọng số (`experiments/checkpoints/q3_digit_mlp.pt`, `q3_digit_mlp_noisy.pt`, `q5_digit_cnn.pt`) và triển khai pipeline 5 bước căn chỉnh miền dữ liệu chuẩn MNIST: tự động đảo nền trắng $\to$ đen, khử nhiễu nền & cắt khung bao, làm dày nhẹ nét quá mảnh (`MaxFilter`), thu nhỏ giữ tỉ lệ vào hộp `20×20` và căn trọng tâm khối lượng về tâm `(13.5, 13.5)` của khung `28×28`.

---

## 3. Tài liệu Học & Hướng dẫn Chạy Nhanh

- **Giáo trình chi tiết lý thuyết & giải thích từng dòng code:** [`PROJECT5_GUIDE.md`](./PROJECT5_GUIDE.md)
- **Web mô phỏng tương tác (mở trực tiếp bằng trình duyệt):** [`project5_interactive_guide.html`](./project5_interactive_guide.html)

```powershell
# 1. Chấm điểm tự động Project 5 (25/25 điểm)
cd machinelearning
python autograder.py

# 2. Chạy thí nghiệm nhận dạng chữ số trong môi trường nhiễu (sinh CSV + 2 biểu đồ)
cd ..
python experiments/exp_noise.py

# 3. Test ảnh chữ số tự vẽ từ MS Paint (tự mở hộp thoại chọn ảnh Windows)
python experiments/test_paint_digit.py
```
