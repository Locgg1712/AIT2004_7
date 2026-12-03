# Giáo trình Tự học Toàn diện Project 5 — Machine Learning (CS188) & Phần Mở Rộng

Tài liệu này được biên soạn theo phong cách **giáo trình tự học từ gốc đến ngọn**, kết hợp chặt chẽ giữa **lý thuyết Mạng Nơ-ron (Neural Networks)**, **giải thích chi tiết từng dòng code thực tế** trong repository và **phân tích chuyên sâu Phần Mở Rộng (`experiments/exp_ml.py`)**:

- **Chương 1 — Lý thuyết Nền tảng về Mạng Nơ-ron & Học sâu:** Nơ-ron nhân tạo, lớp tuyến tính, hàm kích hoạt phi tuyến (ReLU, Softmax), MLP, hàm mất mát (MSE, Cross-Entropy), Backpropagation & Autograd, tối ưu hóa SGD/Adam, Overfitting & Early Stopping, cùng bức tranh tiến hóa 4 kiến trúc (`Perceptron/MLP` → `RNN` → `CNN` → `Self-Attention/Transformer`).
- **Chương 2 — Giải phẫu Code chi tiết Project 5 (`machinelearning/`):** Trích đầy đủ code và giải thích từng dòng cho Q1 → Q6 trong `models.py`, `losses.py`, `train.py`, biểu điểm `autograder.py`, và hai tệp GPT mini (`gpt_model.py`, `chargpt.py`).
- **Chương 3 — Phần Mở Rộng (`experiments/exp_ml.py`):** Giải thích toàn bộ code thiết kế thí nghiệm và phân tích kết quả thực nghiệm của **4 thí nghiệm G, H, H2, I** kèm số liệu CSV và hình vẽ trực quan.

---

# CHƯƠNG 1: LÝ THUYẾT NỀN TẢNG VỀ MẠNG NƠ-RON (NEURAL NETWORKS)

## 1.1. Nơ-ron nhân tạo và Lớp tuyến tính (`torch.nn.Linear`)

Một **nơ-ron nhân tạo** (hay nút tính toán) nhận đầu vào là một vector đặc trưng $x = (x_1, x_2, \dots, x_d) \in \mathbb{R}^d$, nhân từng đặc trưng với một **trọng số (weight)** $w_i$ thể hiện mức độ quan trọng, cộng dồn lại rồi cộng thêm một **hệ số dịch (bias)** $b \in \mathbb{R}$:

$$z = \sum_{i=1}^{d} w_i x_i + b = w^\top x + b$$

Khi ghép song song $m$ nơ-ron lại thành một **lớp kết nối đầy đủ (Fully Connected Layer / `Linear(in_features=d, out_features=m)`)** và xử lý cùng lúc một lô (batch) gồm $B$ mẫu dữ liệu $X \in \mathbb{R}^{B \times d}$, ta viết gọn dưới dạng phép nhân ma trận:

$$Z = X W^\top + b \qquad \text{với } W \in \mathbb{R}^{m \times d},\; b \in \mathbb{R}^{m},\; Z \in \mathbb{R}^{B \times m}$$

- **Ý nghĩa hình học:** Một lớp `Linear` thực hiện một phép biến đổi **affine** (xoay, co giãn, chiếu và tịnh tiến không gian vector từ $\mathbb{R}^d$ sang $\mathbb{R}^m$).
- **Số tham số cần học** của một lớp `Linear(d, m)` là $d \times m + m$ (ma trận trọng số $W$ và vector bias $b$). Ví dụ trong Q3 (`DigitClassificationModel`), lớp đầu tiên `Linear(784, 256)` có đúng $784 \times 256 + 256 = 200{,}960$ tham số!

---

## 1.2. Tại sao bắt buộc phải có Hàm kích hoạt phi tuyến (Activation Function)?

Giả sử bạn xếp chồng 2 lớp `Linear` liên tiếp mà **không** chèn hàm phi tuyến ở giữa:

$$h = X W_1^\top + b_1, \qquad \hat{y} = h W_2^\top + b_2 = (X W_1^\top + b_1) W_2^\top + b_2 = X \underbrace{(W_1^\top W_2^\top)}_{W_{\text{mới}}^\top} + \underbrace{(b_1 W_2^\top + b_2)}_{b_{\text{mới}}}$$

Kết quả **vẫn chỉ là một lớp tuyến tính duy nhất**! Dù bạn xếp chồng 100 lớp `Linear` không có hàm kích hoạt, mạng vẫn chỉ biểu diễn được đường thẳng/siêu phẳng và hoàn toàn bất lực trước sóng $\sin(x)$ (Q2) hay ảnh chữ số viết tay (Q3).

Vì vậy, sau mỗi lớp ẩn ta luôn áp dụng một **hàm kích hoạt phi tuyến** lên từng phần tử (*element-wise*):

### 1. Sigmoid (Hàm Logistic) — Dùng trong Logistic Regression & Bài tập Slide `14_neural network.pdf`
$$g(z) = \frac{1}{1 + e^{-z}} \in (0, 1), \qquad g'(z) = g(z)\big(1 - g(z)\big)$$
- **Ý nghĩa:** Mềm hóa hàm bước nhảy (step function) cứng nhắc của Perceptron thành xác suất trơn khả vi; tuy nhiên khi $|z|$ lớn, đạo hàm $g'(z) \to 0$ (tối đa chỉ đạt $0.25$ tại $z=0$), dễ gây **triệt tiêu đạo hàm (Vanishing Gradient)** ở mạng nhiều tầng.

### 2. Hyperbolic Tangent ($\tanh$)
$$g(z) = \frac{e^z - e^{-z}}{e^z + e^{-z}} \in (-1, 1), \qquad g'(z) = 1 - g(z)^2$$
- **Ý nghĩa:** Đưa đầu ra đối xứng quanh $0$ (tốt hơn Sigmoid ở các tầng ẩn truyền thống), nhưng vẫn bị bão hòa ở hai đầu khi $|z|$ lớn.

### 3. ReLU (Rectified Linear Unit) — Dùng xuyên suốt Q2, Q3, Q4, Q5, GPT
$$\text{ReLU}(z) = \max(0, z) = \begin{cases} z & \text{nếu } z > 0 \\ 0 & \text{nếu } z \le 0 \end{cases}, \qquad \text{ReLU}'(z) = \begin{cases} 1 & \text{nếu } z > 0 \\ 0 & \text{nếu } z < 0 \end{cases}$$

- **Ưu điểm lớn nhất:** Với miền dương ($z > 0$), đạo hàm luôn bằng **$1$** (không bị thu nhỏ dần về $0$ như Sigmoid hay Tanh vốn có đạo hàm tối đa chỉ $0.25$), nhờ đó giải quyết căn bản hiện tượng **triệt tiêu đạo hàm (Vanishing Gradient)** khi mạng sâu nhiều lớp.
- **Tốc độ tính toán:** Chỉ là phép so sánh với $0$, cực nhanh trên CPU/GPU.
- **Lưu ý quan trọng:** Vì $\text{ReLU}(z) \ge 0$, **không đặt ReLU ở lớp đầu ra cuối cùng** của bài toán hồi quy có giá trị âm (như $\sin(x) \in [-1, 1]$ ở Q2) hay bài toán phân loại xuất raw logits (Q3, Q4, Q5).

### 4. Softmax — Dùng cho xác suất phân loại & trọng số Attention (Q6)
Cho một vector điểm số thô (**logits**) $z = (z_1, \dots, z_K) \in \mathbb{R}^K$, hàm Softmax chuyển nó thành một **phân phối xác suất** (mọi phần tử $\in (0, 1)$ và tổng đúng bằng $1$):

$$p_k = \text{Softmax}(z)_k = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}}$$

- Hàm mũ $e^{z_k}$ khuếch đại khoảng cách giữa phần tử lớn nhất và các phần tử còn lại, đồng thời đảm bảo mọi giá trị đều dương.

---

## 1.3. Mạng Nơ-ron Đa tầng (MLP) Giải Quyết Bài Toán Như Thế Nào?

**MLP (Multi-Layer Perceptron)** là kiến trúc ghép nối tuần tự nhiều tầng gồm: **Tầng đầu vào (Input Layer)** $\to$ **một hay nhiều Tầng ẩn (Hidden Layers)** $\to$ **Tầng đầu ra (Output Layer)**:

```text
Đầu vào X  --->  [Linear + ReLU]  --->  [Linear + ReLU]  --->  [Linear]  --->  Đầu ra (y_pred / logits)
                  (Lớp ẩn 1)             (Lớp ẩn 2)           (Lớp ra)
```

Câu hỏi cốt lõi nhất khi học Mạng Nơ-ron là: **Thực chất bên trong, MLP đang làm gì để giải được những bài toán mà Perceptron đơn lẻ bó tay?** Câu trả lời nằm ở nguyên lý **uốn cong không gian (Space Warping / Feature Transformation)** — hãy nhìn qua 3 ví dụ cụ thể từ dễ đến khó:

### Ví dụ 1 — Cách MLP giải bài toán kinh điển XOR (mà 1 Perceptron bó tay)
Xét bảng chân trị của cổng **XOR** trên mặt phẳng 2D $(x_1, x_2)$:

| $x_1$ | $x_2$ | Nhãn XOR $y$ | $h_1 = \text{OR}(x_1, x_2)$ | $h_2 = \text{AND}(x_1, x_2)$ | Đầu ra $h_1 - h_2 > 0.5$ |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0` | `0` | **`0`** | `0` | `0` | $0 - 0 = 0 \to$ **`0`** |
| `0` | `1` | **`1`** | `1` | `0` | $1 - 0 = 1 \to$ **`1`** |
| `1` | `0` | **`1`** | `1` | `0` | $1 - 0 = 1 \to$ **`1`** |
| `1` | `1` | **`0`** | `1` | `1` | $1 - 1 = 0 \to$ **`0`** |

- **Tại sao 1 Perceptron đơn lẻ thất bại?** Trên mặt phẳng gốc $(x_1, x_2)$, hai điểm nhãn `1` là `(0,1), (1,0)` nằm chéo nhau đối diện với hai điểm nhãn `0` là `(0,0), (1,1)` — **không tồn tại một đường thẳng duy nhất nào** cắt tách được hai nhóm này.
- **Cách tầng ẩn MLP giải quyết:** Tầng ẩn gồm 2 nơ-ron thực hiện 2 phép chiếu phi tuyến tạo ra **hệ tọa độ mới $(h_1, h_2)$**:
  - Nơ-ron 1 học cổng `OR`: $h_1 = \text{step}(x_1 + x_2 - 0.5)$
  - Nơ-ron 2 học cổng `AND`: $h_2 = \text{step}(x_1 + x_2 - 1.5)$
- Trong không gian mới $(h_1, h_2)$, hai điểm chéo `(0,1)` và `(1,0)` **bị kéo chập vào cùng một tọa độ `(1, 0)`**, tách biệt hoàn toàn với `(0, 0)` và `(1, 1)`! Lúc này, **tầng đầu ra** chỉ cần đúng **1 đường thẳng tuyến tính** $h_1 - h_2 - 0.5 > 0$ là phân loại chính xác 100%!
- **Bản chất tổng quát:** Các tầng ẩn của MLP không "đoán mò" — chúng **biến đổi dần không gian dữ liệu phi tuyến rối rắm thành một không gian đặc trưng mới nơi dữ liệu trở nên khả tách tuyến tính** để lớp `Linear` cuối cùng giải quyết dễ dàng.

### Ví dụ 2 — Cách MLP xấp xỉ đường cong $\sin(x)$ (Q2 `RegressionModel`)
Với hàm kích hoạt ReLU, mỗi nơ-ron tầng ẩn tính $\text{ReLU}(w_i x + b_i) = \max(0, w_i x + b_i)$ — về mặt đồ thị, đây là một **tia thẳng bị bẻ gãy (hinge)** tại đúng điểm $x_i = -b_i / w_i$ (bằng $0$ ở một phía, tăng tuyến tính ở phía còn lại).
- Khi lớp tiếp theo lấy tổng có trọng số $\sum_i c_i \max(0, w_i x + b_i) + d$, ta đang **cộng chồng 128 đoạn thẳng có điểm bẻ gãy khác nhau** để tạo ra một **đường gấp khúc liên tục (piecewise linear function)**.
- Càng nhiều nơ-ron (và 2 tầng ẩn `128 → 128`), số đoạn gấp khúc tăng lên rất lớn, bám sát mượt mà toàn bộ đường cong $\sin(x)$ trên $[-2\pi, 2\pi]$. Đây chính là trực giác hình học của **Định lý Xấp xỉ Phổ quát (Universal Approximation Theorem)**: chỉ cần 1 tầng ẩn đủ rộng với hàm phi tuyến, MLP có thể xấp xỉ bất kỳ hàm liên tục nào trên miền đóng bị chặn với sai số nhỏ tùy ý.

### Ví dụ 3 — Cách MLP giải phân loại ảnh MNIST 784 chiều (Q3 `DigitClassificationModel`)
- **Tầng ẩn 1 (`Linear(784, 256) + ReLU`):** Mỗi nơ-ron trong 256 nơ-ron có 784 trọng số tương ứng một "mặt nạ dò nét" $28\times 28$ (ví dụ: nơ-ron #12 sáng mạnh khi có nét cong phía trên, nơ-ron #87 sáng mạnh khi có nét gạch ngang ở đáy).
- **Tầng ẩn 2 (`Linear(256, 128) + ReLU`):** Tổ hợp các nét rời rạc ở tầng 1 thành bộ phận có nghĩa hơn (vòng tròn kín phía trên + nét cong phía dưới $\to$ đặc trưng của số `8` hoặc `9`).
- **Tầng đầu ra (`Linear(128, 10)`):** Chấm điểm tuyến tính (raw logits) cho 10 chữ số `0..9` dựa trên tổ hợp đặc trưng cấp cao từ tầng 2.

---

## 1.4. Các Hàm Mất Mát (Loss Functions) — Chi Tiết Toán Học & Ví Dụ Số

Mạng nơ-ron khởi đầu với trọng số ngẫu nhiên nên dự đoán hoàn toàn sai. **Hàm mất mát $\mathcal{L}(\theta)$** quy đổi sai lệch giữa dự đoán $\hat{y}$ và nhãn thật $y$ thành **một con số vô hướng (scalar)** duy nhất để đo "mạng đang dở đến mức nào".

> **Câu hỏi quan trọng:** *Tại sao không dùng luôn "tỷ lệ đoán sai" (0-1 Loss = số câu sai / tổng số câu) để tối ưu?*
> Vì hàm 0-1 Loss là hàm bậc thang rời rạc: khi nhích trọng số $w$ đi một chút ($+0.001$), số câu đoán đúng thường **không đổi**, nên đạo hàm $\frac{\partial \mathcal{L}}{\partial w} = 0$ ở hầu hết mọi nơi (và không tồn tại ở bước nhảy). Gradient Descent sẽ đứng chết trân! Do đó ta bắt buộc phải dùng các hàm mất mát **trơn và khả vi** như **MSE** và **Cross-Entropy**.

### 1. Mean Squared Error (MSE) — Dùng cho bài toán Hồi quy (Q2)
$$\mathcal{L}_{\text{MSE}} = \frac{1}{B} \sum_{i=1}^{B} (\hat{y}_i - y_i)^2$$

- **Ý nghĩa & Ví dụ số:**
  - Nếu sai lệch $|\hat{y} - y| = 0.1 \implies$ mất mát là $0.1^2 = 0.01$ (rất nhỏ).
  - Nếu sai lệch $|\hat{y} - y| = 2.0 \implies$ mất mát là $2.0^2 = 4.0$ (bị phạt nặng gấp **400 lần**!).
  - Về mặt thống kê, tối thiểu hóa MSE tương đương với **Ước lượng Cực đại Hợp lý (Maximum Likelihood Estimation — MLE)** khi giả định nhiễu đo lường tuân theo phân phối chuẩn Gaussian.
- **Đạo hàm theo dự đoán $\hat{y}_i$:**
  $$\frac{\partial \mathcal{L}_{\text{MSE}}}{\partial \hat{y}_i} = \frac{2}{B}(\hat{y}_i - y_i)$$
  - *Trực giác lực kéo:* Sai càng xa thì độ lớn đạo hàm càng lớn $\implies$ bước cập nhật kéo mạnh hơn; khi $\hat{y}_i \to y_i$ thì đạo hàm tự nhỏ dần về $0$ giúp hội tụ êm vào đáy.

### 2. Cross-Entropy Loss — Dùng cho bài toán Phân loại đa lớp & Ngôn ngữ (Q3, Q4, Q5, Q7, H2, I)
Cho vector điểm thô (**logits**) $z = (z_1, \dots, z_K) \in \mathbb{R}^K$, xác suất dự đoán $p = \text{Softmax}(z)$ với $p_k = \frac{e^{z_k}}{\sum_{j=1}^K e^{z_j}}$, và nhãn thật dạng one-hot $y \in \{0, 1\}^K$ ($y_c = 1$ tại đúng lớp thật $c$, bằng $0$ ở mọi lớp khác):

$$\mathcal{L}_{\text{CE}} = -\sum_{k=1}^{K} y_k \log(p_k) = -\log(p_c) = -z_c + \log\!\left(\sum_{j=1}^{K} e^{z_j}\right)$$

- **Ý nghĩa từ Lý thuyết Thông tin (Độ bất ngờ — Surprisal):** $-\log(p_c)$ đo mức độ "bất ngờ" của mô hình khi thấy đáp án thật là lớp $c$.
- **Ví dụ số cụ thể trên bài toán 3 lớp (`K = 3`):**
  Giả sử mạng xuất ra logits $z = [2.0,\; 1.0,\; 0.1]$. Qua Softmax:
  $$e^{2.0} \approx 7.389,\quad e^{1.0} \approx 2.718,\quad e^{0.1} \approx 1.105 \;\implies\; \text{Tổng} \approx 11.212$$
  $$p = \text{Softmax}(z) \approx [0.659,\; 0.242,\; 0.099]$$
  - Nếu đáp án thật là **lớp 0** ($p_0 = 0.659$): $\mathcal{L}_{\text{CE}} = -\ln(0.659) \approx \mathbf{0.417}$ (phạt nhẹ).
  - Nếu đáp án thật là **lớp 2** ($p_2 = 0.099$): $\mathcal{L}_{\text{CE}} = -\ln(0.099) \approx \mathbf{2.313}$ (phạt nặng gấp **5.5 lần**!).
  - Nếu mô hình dự đoán sai quá tự tin ($p_c = 0.001$): $-\ln(0.001) \approx \mathbf{6.91}$ — hình phạt tăng vọt tiến tới $+\infty$ khi $p_c \to 0$.
- **Đạo hàm cực đẹp của `Softmax + Cross-Entropy` theo từng logit $z_k$:**
  $$\frac{\partial \mathcal{L}_{\text{CE}}}{\partial z_k} = p_k - y_k$$
  - *Hãy nhìn vẻ đẹp của công thức này:*
    - Tại **lớp đúng $c$** ($y_c = 1$): đạo hàm là $p_c - 1 < 0$. Khi cập nhật ngược dấu gradient ($z_c \leftarrow z_c - \eta(p_c - 1) = z_c + \eta(1 - p_c)$), logit $z_c$ được **đẩy tăng lên** tỷ lệ thuận với phần còn thiếu $(1 - p_c)$.
    - Tại **các lớp sai $k \ne c$** ($y_k = 0$): đạo hàm là $p_k > 0$. Cập nhật $z_k \leftarrow z_k - \eta p_k$ sẽ **ép logit lớp sai giảm xuống** — lớp sai nào đang có xác suất $p_k$ lớn càng bị ép giảm mạnh!
- **Tại sao phân loại dùng Cross-Entropy chứ không dùng MSE?**
  Nếu dùng MSE trên đầu ra Softmax, đạo hàm bị nhân thêm hệ số $p_c(1 - p_c)$ của Softmax. Khi mô hình đoán **sai hoàn toàn** ($p_c \approx 0.0001$), tích $p_c(1 - p_c) \approx 0.0001$ làm gradient **bị bóp nghẹt gần như bằng 0**, mạng rất khó tự sửa sai! Ngược lại, Cross-Entropy triệt tiêu đúng mẫu số đó nên đạo hàm là $p_c - 1 \approx -1$ — đoán càng sai thì lực sửa sai càng mạnh!
- **Chi tiết triển khai trong PyTorch (`torch.nn.functional.cross_entropy`):**
  1. **Log-Sum-Exp trick chống tràn số:** Thay vì tính $e^{z_j}$ trực tiếp (nếu $z_j = 1000$ sẽ tràn thành `inf`), PyTorch tự trừ $M = \max_j z_j$:
     $$\log\sum_j e^{z_j} = M + \log\sum_j e^{z_j - M}$$
  2. **Bắt buộc truyền Raw Logits:** Vì `cross_entropy` đã tự tính `LogSoftmax + NLLLoss` bên trong, **tuyệt đối không** gọi `softmax` ở cuối model trước khi truyền vào `cross_entropy`.
  3. **Hai định dạng nhãn `y`:** PyTorch chấp nhận cả **one-hot float tensor** `(B, K)` (như Q3, Q4, Q5) lẫn **chỉ số lớp nguyên `LongTensor`** `(B,)` (như `gpt_model.py`, Thí nghiệm H2 và I).

---

## 1.5. Lan truyền thuận, Lan truyền ngược (Backpropagation) & Autograd

Làm sao để biết phải tăng hay giảm từng con số trong hàng trăm nghìn trọng số $W, b$ để $\mathcal{L}$ giảm xuống? Câu trả lời là **Gradient (vector đạo hàm riêng)** $\nabla_\theta \mathcal{L}$ — chỉ hướng làm hàm mất mát **tăng** nhanh nhất; do đó đi ngược hướng ($-\nabla_\theta \mathcal{L}$) sẽ làm hàm mất mát **giảm** nhanh nhất.

### Cơ chế Backpropagation theo Quy tắc dây chuyền (Chain Rule)
Xét mạng 2 lớp: $z_1 = x W_1^\top + b_1 \;\to\; h = \text{ReLU}(z_1) \;\to\; \hat{y} = h W_2^\top + b_2 \;\to\; \mathcal{L}(\hat{y}, y)$.
- **Pha thuận (Forward pass):** Tính từ trái sang phải ($x \to z_1 \to h \to \hat{y} \to \mathcal{L}$) và **lưu toàn bộ giá trị kích hoạt trung gian** ($x, z_1, h, \hat{y}$) trong RAM.
- **Pha ngược (Backward pass):** Áp dụng quy tắc dây chuyền từ phải sang trái, tận dụng lại các đạo hàm đã tính ở tầng sau (nhờ đó tránh tính lặp lại theo cấp số nhân):
  $$\frac{\partial \mathcal{L}}{\partial W_2} = \frac{\partial \mathcal{L}}{\partial \hat{y}} \cdot \frac{\partial \hat{y}}{\partial W_2}, \qquad \frac{\partial \mathcal{L}}{\partial W_1} = \underbrace{\left(\frac{\partial \mathcal{L}}{\partial \hat{y}} \cdot \frac{\partial \hat{y}}{\partial h} \cdot \frac{\partial h}{\partial z_1}\right)}_{\delta_1 \text{ (tín hiệu lỗi truyền về lớp 1)}} \cdot \frac{\partial z_1}{\partial W_1}$$

### Ví dụ tính tay đầy đủ 1 bước Forward → Backward → Update
Giả sử có 1 mạng nhỏ 1-1-1 với đầu vào $x = 2.0$, nhãn thật $y = 1.0$, trọng số ban đầu $w_1 = 0.5,\; b_1 = 0.0,\; w_2 = -1.5,\; b_2 = 0.5$, hàm kích hoạt ReLU, hàm mất mát $\mathcal{L} = (\hat{y} - y)^2$, tốc độ học $\eta = 0.1$:

1. **Pha Forward (Tính dự đoán & Loss):**
   - Tầng 1: $z_1 = w_1 x + b_1 = 0.5 \times 2.0 + 0.0 = 1.0 \;\implies\; h = \text{ReLU}(1.0) = 1.0$
   - Tầng 2: $\hat{y} = w_2 h + b_2 = (-1.5) \times 1.0 + 0.5 = -1.0$
   - Mất mát: $\mathcal{L} = (-1.0 - 1.0)^2 = \mathbf{4.0}$

2. **Pha Backward (Đi ngược từ $\mathcal{L}$ về từng trọng số):**
   - Đạo hàm theo đầu ra: $\frac{\partial \mathcal{L}}{\partial \hat{y}} = 2(\hat{y} - y) = 2(-1.0 - 1.0) = \mathbf{-4.0}$
   - Đạo hàm cho tầng 2:
     $$\frac{\partial \mathcal{L}}{\partial w_2} = \frac{\partial \mathcal{L}}{\partial \hat{y}} \cdot h = (-4.0)(1.0) = \mathbf{-4.0}, \qquad \frac{\partial \mathcal{L}}{\partial b_2} = (-4.0)(1) = \mathbf{-4.0}$$
   - Truyền lỗi ngược qua tầng 2 về $h$ và qua ReLU về $z_1$:
     $$\frac{\partial \mathcal{L}}{\partial h} = \frac{\partial \mathcal{L}}{\partial \hat{y}} \cdot w_2 = (-4.0)(-1.5) = \mathbf{+6.0}$$
     $$\frac{\partial \mathcal{L}}{\partial z_1} = \frac{\partial \mathcal{L}}{\partial h} \cdot \text{ReLU}'(1.0) = (+6.0)(1) = \mathbf{+6.0}$$
   - Đạo hàm cho tầng 1:
     $$\frac{\partial \mathcal{L}}{\partial w_1} = \frac{\partial \mathcal{L}}{\partial z_1} \cdot x = (+6.0)(2.0) = \mathbf{+12.0}, \qquad \frac{\partial \mathcal{L}}{\partial b_1} = (+6.0)(1) = \mathbf{+6.0}$$

3. **Bước cập nhật Gradient Descent ($\theta \leftarrow \theta - 0.1 \cdot \nabla_\theta \mathcal{L}$):**
   - $w_2^{\text{mới}} = -1.5 - 0.1(-4.0) = -1.1$, $b_2^{\text{mới}} = 0.5 - 0.1(-4.0) = 0.9$
   - $w_1^{\text{mới}} = 0.5 - 0.1(12.0) = -0.7$, $b_1^{\text{mới}} = 0.0 - 0.1(6.0) = -0.6$
   - Kiểm tra lại ngay sau 1 bước: $z_1^{\text{mới}} = (-0.7)(2.0) - 0.6 = -2.0 \implies h^{\text{mới}} = \text{ReLU}(-2.0) = 0 \implies \hat{y}^{\text{mới}} = 0.9 \implies \mathcal{L}^{\text{mới}} = (0.9 - 1.0)^2 = \mathbf{0.01}$ (giảm mạnh từ `4.0` xuống `0.01` chỉ sau 1 bước!).

### PyTorch Autograd hoạt động thế nào bên dưới?
- Mọi tham số (`Parameter`) mặc định có `requires_grad=True`.
- Khi thực hiện các phép toán trong `forward`, PyTorch âm thầm dựng một **Đồ thị tính toán động (Dynamic Computation Graph)**, gắn thuộc tính `grad_fn` vào từng tensor trung gian (và lưu các tensor kích hoạt này vào RAM — chính là nguồn gốc của chỉ số `TotalActKB` trong Thí nghiệm H).
- Khi gọi `loss.backward()`, PyTorch duyệt ngược đồ thị theo thứ tự tô-pô, áp dụng Chain Rule, **cộng dồn (`+=`)** kết quả vào `param.grad`, rồi mặc định giải phóng đồ thị để thu hồi RAM.
- Vì `.grad` bị cộng dồn sau mỗi lần `backward()`, ta **bắt buộc gọi `optimizer.zero_grad()`** (hoặc `model.zero_grad(set_to_none=True)`) trước batch kế tiếp.
- Khi đánh giá (`eval`) hoặc suy luận (`generate`), ta bọc trong **`with torch.no_grad():`** để tắt hoàn toàn việc lưu đồ thị tính toán, giúp giảm mạnh RAM và chạy nhanh hơn.

### Đối chiếu Ký hiệu Backpropagation trong Slide Môn học (`14_neural network.pdf` — NotebookLM)
Trong slide bài giảng AIT2004 (theo Rumelhart, Hinton & Williams, 1986), thuật toán Backpropagation với hàm kích hoạt $g$ và tốc độ học $\alpha$ được viết tường minh thành 2 pha trên từng nút mạng:
1. **Pha 1 — Lan truyền xuôi (Feedforward):** Với mỗi nút $j$ ở tầng $m = 2 \dots k$:
   $$in_j \leftarrow \sum_{\text{cạnh }(i, j)} w_{ij} a_i, \qquad a_j \leftarrow g(in_j)$$
2. **Pha 2 — Lan truyền ngược sai số (Backpropagation):**
   - Tại tầng đầu ra $L_k$: $\Delta_j \leftarrow g'(in_j)(y_j - a_j)$
   - Tại các tầng ẩn $m = k-1$ lùi về $2$: $\Delta_i \leftarrow g'(in_i)\sum_{\text{cạnh }(i,j)} w_{ij}\Delta_j$
   - Cập nhật trọng số: $w_{ij} \leftarrow w_{ij} + \alpha\, a_i \Delta_j$

> **Liên hệ với bài tập lớn:** Quy tắc viết tay trên slide hoàn toàn đồng nhất với phép tính `loss.backward()` + `optimizer.step()` trong PyTorch — điểm khác biệt duy nhất là PyTorch tự động hóa quy tắc dây chuyền cho mọi kiến trúc phức tạp (`RNN`, `Convolve`, `Attention`) và thay hàm kích hoạt Sigmoid bằng ReLU + Adam/Cross-Entropy. Ngoài ra, slide dùng nhãn nhị phân $y \in \{0, 1\}$ cho Perceptron ($w_j \leftarrow w_j + \alpha x_{ij}(y_i - h_{\bar{w}}(\bar{x}_i))$), còn Project 5 Q1 dùng nhãn $y \in \{-1, +1\}$ ($\alpha = 1$) nên khi đoán sai thì cập nhật $w \leftarrow w + y \cdot x$ (cùng bản chất đại số).

---

## 1.6. Thuật toán Tối ưu hóa: Batch GD, Mini-batch SGD & Adam

### 1. So sánh 3 chế độ Gradient Descent
Công thức gốc với tốc độ học (*learning rate*) $\eta > 0$: $\theta_{t+1} = \theta_t - \eta \nabla_\theta \mathcal{L}(\theta_t)$.

| Chế độ | Kích thước lô (`batch_size`) | Đặc điểm & Đánh đổi |
| :--- | :---: | :--- |
| **Batch GD** | Toàn bộ tập train ($N$) | Gradient chính xác tuyệt đối, nhưng 1 bước cập nhật phải quét hết 60.000 ảnh MNIST → cực chậm, tốn RAM |
| **Stochastic GD (SGD)** | `1` mẫu (như Q1) | Cập nhật tức thì sau từng mẫu, nhưng đường đi dao động zíc-zắc rất mạnh, không tận dụng được nhân ma trận song song |
| **Mini-batch SGD** | `32, 64, 128` (Q2–Q5) | **Điểm cân bằng vàng:** Vừa chạy song song cực nhanh trên tensor, vừa giữ chút nhiễu thống kê giúp thoát cực tiểu địa phương nông |

- **Ảnh hưởng của tốc độ học $\eta$ (`lr`):**
  - $\eta$ quá nhỏ (`1e-6`): hội tụ chậm như rùa, dễ mắc kẹt ở vùng phẳng (*saddle point*).
  - $\eta$ quá lớn (`1.0`): bước nhảy văng qua hai bờ thung lũng làm loss tăng vọt lên `inf`/`NaN`.
  - Trong Project 5: bài toán nhỏ/mượt dùng `lr` lớn hơn (`Q2: 0.01`, `Q5: 0.005`), bài toán nhiều dữ liệu hoặc chuỗi dùng `lr` vừa (`Q3, Q4: 0.001`), còn Transformer sâu 6 tầng (`chargpt.py`) cần `lr` rất nhỏ (`0.00004`–`0.0004`) để không phá vỡ ma trận Attention.

### 2. Trình tối ưu Adam (`torch.optim.Adam`) — Vì sao hầu hết bài toán Q2–Q7 đều dùng Adam?
SGD thuần dùng **cùng một tốc độ học $\eta$ cho mọi tham số**, nhưng trong mạng sâu có chiều rất dốc (gradient lớn) và chiều rất thoải (gradient nhỏ). **Adam (*Adaptive Moment Estimation*)** giải quyết bằng cách kết hợp 2 cơ chế:

1. **Momentum (Động lượng — Moment bậc 1, mặc định $\beta_1 = 0.9$):**
   $$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t$$
   *Trực giác vật lý:* Giống một quả bóng nặng lăn xuống thung lũng — nó tích lũy quán tính theo hướng dốc chính (giúp vượt nhanh qua vùng phẳng) và tự triệt tiêu dao động zíc-zắc qua lại hai bên thành thung lũng.
2. **RMSProp (Tự co giãn bước nhảy theo từng tham số — Moment bậc 2, mặc định $\beta_2 = 0.999$):**
   $$v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2$$
   *Trực giác:* Lưu độ lớn trung bình của bình phương gradient cho **từng trọng số riêng lẻ**. Trọng số nào có $g_t^2$ lớn (dốc đứng) sẽ bị chia cho $\sqrt{v_t}$ lớn (tự hãm phanh); trọng số nào hiếm khi có gradient lớn sẽ được chia cho $\sqrt{v_t}$ nhỏ (tự tăng tốc).
3. **Hiệu chỉnh thiên lệch khởi tạo (Bias Correction) & Cập nhật:**
   Do ban đầu $m_0 = 0, v_0 = 0$, ở các bước $t$ đầu tiên $m_t, v_t$ bị kéo lệch về $0$. Adam chia cho $(1 - \beta^t)$ để khử lệch:
   $$\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \qquad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}, \qquad \theta_{t+1} = \theta_t - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon} \quad (\epsilon = 10^{-8})$$

---

## 1.7. Khái quát hóa (Generalization), Underfitting, Overfitting & Early Stopping

Mục tiêu cuối cùng của Machine Learning **không phải là thuộc lòng tập huấn luyện**, mà là dự đoán đúng trên dữ liệu mới chưa từng thấy (**Khái quát hóa — Generalization**).

### Phân biệt 3 trạng thái khi theo dõi `train_loss` và `val_loss`

| Trạng thái | Biểu hiện trên `train` vs `val` | Nguyên nhân | Cách xử lý |
| :--- | :--- | :--- | :--- |
| **Underfitting (Học thiếu)** | Cả `train_loss` và `val_loss` đều **cao** | Mạng quá nhỏ, học chưa đủ số epoch, hoặc mất tính phi tuyến (vd: quên ReLU) | Tăng kích thước mạng, tăng số epoch, chỉnh `lr` |
| **Điểm tối ưu (Good Fit)** | Cả `train_loss` và `val_loss` đều **thấp** và gần nhau | Mạng nắm bắt được quy luật thật của dữ liệu | Dừng huấn luyện tại đây! |
| **Overfitting (Học vẹt)** | `train_loss` tiếp tục **giảm về 0**, nhưng `val_loss` **đứng yên hoặc tăng ngược lên** | Mạng quá nhiều tham số so với ít dữ liệu → học thuộc cả nhiễu của tập train (thấy rõ ở Q5 với 200 ảnh, hay H2 ở epoch 12) | **Early Stopping**, tăng dữ liệu, giảm kích thước mạng hoặc thêm regularization |

### Quy trình 3 tập dữ liệu & Early Stopping trong Project 5
1. **Train set:** Chỉ dùng để tính `loss.backward()` và cập nhật trọng số.
2. **Validation (Dev) set:** Không bao giờ dùng để cập nhật trọng số; dùng sau mỗi epoch để đo `dataset.get_validation_accuracy()` và thực hiện **Early Stopping** (Q3 dừng ở `>= 0.978`, Q4 dừng ở `>= 0.85`, Q5 dừng ở `>= 0.88` với trần `30` epochs).
3. **Test set:** Giữ kín hoàn toàn cho tới lúc `autograder.py` chấm điểm cuối cùng để đo khả năng khái quát hóa khách quan.

---

## 1.8. Bức tranh Tiến hóa 4 Họ Kiến trúc trong Project 5

Project 5 được thiết kế cực kỳ tinh tế: đi đúng theo lịch sử tiến hóa của Deep Learning qua 4 thế hệ kiến trúc:

| Thế hệ | Bài toán trong P5 | Đặc trưng cấu trúc (Inductive Bias) | Điểm mạnh | Hạn chế dẫn tới thế hệ sau |
| :--- | :--- | :--- | :--- | :--- |
| **1. Perceptron & MLP** | Q1, Q2, Q3 | Kết nối dày đặc mọi đầu vào (`Linear`) | Tổng quát cho dữ liệu vector cố định | Không hiểu cấu trúc không gian 2D (ảnh); không nhận chuỗi có độ dài thay đổi |
| **2. RNN** | Q4 (`LanguageID`) | **Chia sẻ trọng số theo thời gian** ($W_x, W_h$ dùng lặp lại cho mọi bước $t$) | Xử lý chuỗi dài tùy ý $L$ với số tham số cố định | Phải xử lý tuần tự từng bước (khó song song hóa); khó nhớ ngữ cảnh rất dài |
| **3. CNN (Tích chập)** | Q5 (`Convolve`, CNN) | **Chia sẻ trọng số theo không gian** (cùng bộ lọc $3\times 3$ trượt khắp ảnh) | Học đặc trưng cục bộ bất biến dịch chuyển; rất ít tham số | Vùng nhìn cục bộ; cần xếp nhiều lớp mới nhìn bao quát toàn cảnh |
| **4. Self-Attention / Transformer** | Q6 (`Attention`, `GPT`) | Mọi vị trí $i$ **trực tiếp** đối chiếu với mọi vị trí $j \le i$ qua $Q K^\top$ | Song song hóa hoàn toàn theo chiều $T$; kết nối xa trong 1 bước nhảy | Chi phí tính toán & bộ nhớ tăng bậc hai $\mathcal{O}(T^2)$ theo độ dài chuỗi (Thí nghiệm H) |

---

# CHƯƠNG 2: GIẢI PHẪU CODE CHI TIẾT PROJECT 5 (`machinelearning/`)

## 2.0. Cấu trúc Thư mục, Ràng buộc Import & Biểu điểm `autograder.py`

### Bản đồ & Phân loại Nguồn gốc Tệp (File Provenance)

Để học đúng trọng tâm và phân biệt rõ **tệp có sẵn từ đề CS188**, **tệp bài làm sinh viên** và **tệp tự viết thêm cho phần mở rộng**:

| Tệp | Phân loại nguồn gốc | Vai trò & Thành phần chính |
| :--- | :--- | :--- |
| [`machinelearning/backend.py`](machinelearning/backend.py) | **Có sẵn từ đề CS188** (giữ nguyên) | Nạp dữ liệu, chia train/dev/test, `DataLoader`, `get_validation_accuracy()` |
| [`machinelearning/autograder.py`](machinelearning/autograder.py) | **Có sẵn từ đề CS188** (giữ nguyên) | Bộ chấm điểm tự động **25 điểm** (Q1–Q6) |
| [`machinelearning/gpt_model.py`](machinelearning/gpt_model.py) | **Có sẵn từ đề CS188** *(chuyển thể từ `minGPT` của Andrej Karpathy)* | Khung `Transformer_Block` & `Character_GPT` ghép từ `Attention` (Q6) |
| [`machinelearning/chargpt.py`](machinelearning/chargpt.py) | **Có sẵn từ đề CS188** *(chuyển thể từ `minGPT` của Andrej Karpathy)* | Script mẫu huấn luyện `Character_GPT` trên `input.txt` (`CharDataset`, `train_single_iteration`) |
| [`machinelearning/models.py`](machinelearning/models.py) | **Bài làm Q1–Q6** (sửa phần `YOUR CODE HERE`) | `PerceptronModel`, `RegressionModel`, `DigitClassificationModel`, `LanguageIDModel`, `Convolve`, `DigitConvolutionalModel`, `Attention` |
| [`machinelearning/losses.py`](machinelearning/losses.py) | **Bài làm Q2–Q5** (sửa phần `YOUR CODE HERE`) | `regression_loss`, `digitclassifier_loss`, `languageid_loss`, `digitconvolution_Loss` |
| [`machinelearning/train.py`](machinelearning/train.py) | **Bài làm Q1–Q5** (sửa phần `YOUR CODE HERE`) | `train_perceptron`, `train_regression`, `train_digitclassifier`, `train_languageid`, `Train_DigitConvolution` |
| [`experiments/exp_ml.py`](experiments/exp_ml.py) | **Tự viết thêm (Phần Mở Rộng)** | Thí nghiệm G (`Convolve` scaling), H (`Attention` scaling), H2 (`CharAttentionLM`), I (`Imitation Learning` trên `MegaCity 31x21`) |
| [`experiments/plot_all_figures.py`](experiments/plot_all_figures.py) & [`experiments/summarize.py`](experiments/summarize.py) | **Tự viết thêm (Phần Mở Rộng)** | Sinh 4 biểu đồ PNG (`p5_*.png`) và tính hồi quy log-log từ CSV |
| [`PROJECT5_GUIDE.md`](PROJECT5_GUIDE.md) | **Tự viết thêm (Tài liệu học)** | Giáo trình tự học Project 5 & Phần mở rộng |

### Ràng buộc Import nghiêm ngặt của Gradescope
Ở đầu [`models.py`](machinelearning/models.py) (dòng 1–14) và [`train.py`](machinelearning/train.py) (dòng 1–12), đề CS188 **cấm thay đổi danh sách `import`**:
- `models.py` chỉ được dùng: `stack`, `tril`, `Module`, `Parameter`, `Linear`, `tensor`, `tensordot`, `ones`, `matmul`, `zeros`, `relu`, `softmax`, `movedim`. *(Đây là lý do ở Q5 ta phải tự viết `Convolve` bằng tensor slicing chứ không được gọi `F.conv2d`!)*
- `train.py` chỉ được dùng: `no_grad`, `DataLoader`, `optim`, `tensor`, `movedim`, và 4 hàm loss từ `losses.py`.

### Biểu điểm và Yêu cầu chính xác của `autograder.py`

| Câu hỏi | Điểm | Kiểm tra cấu trúc / Gradient | Ngưỡng vượt qua để đạt điểm tối đa |
| :---: | :---: | :--- | :--- |
| **Q1** | **5** | Sanity check cập nhật trọng số (2 điểm) | `accuracy == 100%` trên `PerceptronDataset` (3 điểm) |
| **Q2** | **5** | Kiểm tra gradient (2 điểm) | `train_loss <= 0.02` trên `RegressionDataset` (3 điểm) |
| **Q3** | **5** | Kiểm tra gradient (2 điểm) | `test_accuracy >= 0.97` trên 5.000 ảnh test MNIST (3 điểm) |
| **Q4** | **5** | Kiểm tra gradient trên 4 cặp `(B,L)`: `(1,1), (2,1), (2,6), (4,8)` (2 điểm) | `test_accuracy >= 0.81` trên `LanguageIDDataset` (3 điểm) |
| **Q5** | **3** | `Convolve()` khớp với `np.einsum` trượt cửa sổ (1 điểm) | `test_accuracy >= 0.80` trên `DigitClassificationDataset2` (2 điểm) |
| **Q6** | **2** | `Attention` khớp công thức tham chiếu với trọng số ngẫu nhiên trên `block_size in [2, 4, 16]` | **2 / 2 điểm** |
| **Q7** *(không chấm)* | **0** | `character-GPT` ([gpt_model.py](machinelearning/gpt_model.py) & [chargpt.py](machinelearning/chargpt.py)) — chuyển thể từ `minGPT` của Andrej Karpathy | Không chấm trong `autograder.py` (cần tải `input.txt` để chạy thử) |
| **Q8** *(Gradescope)* | **1** | *AI Usage Reflection and Collaborators* | Điền khai báo trung thực trên Gradescope |

---

## 2.1. Q1 — Perceptron Nhị Phân (`PerceptronModel` & `train_perceptron`)

### Dữ liệu & Toán học
- **`PerceptronDataset` (`backend.py`):** 500 điểm 3 chiều (2 tọa độ + 1 chiều bias hằng số, `dimensions = 3`), khả tách tuyến tính theo siêu phẳng `x[:, 0] + 2 * x[:, 1] - 1 >= 0`, nhãn $y \in \{+1, -1\}$.
- **Phân loại:** Tính điểm $s = w^\top x$; dự đoán $\hat{y} = +1$ nếu $s \ge 0$, ngược lại $-1$.
- **Học khi sai ($\hat{y} \ne y$):** Cập nhật $w \leftarrow w + y \cdot x$. Chứng minh ngắn:
  $$(w + y x)^\top x = w^\top x + y \|x\|^2$$
  Nếu $y = +1$ mà $w^\top x < 0$, ta cộng $\|x\|^2 > 0$ kéo điểm về phía dương; nếu $y = -1$ mà $w^\top x \ge 0$, ta trừ $\|x\|^2$ kéo điểm về phía âm. Theo Định lý Hội tụ Perceptron (Novikoff), trên dữ liệu khả tách tuyến tính, thuật toán chắc chắn dừng sau hữu hạn bước.

### Code thực tế & Giải thích từng dòng

**1. Mô hình — [`machinelearning/models.py`](machinelearning/models.py) (dòng 23–78):**
```python
class PerceptronModel(Module):
    def __init__(self, dimensions):
        super(PerceptronModel, self).__init__()
        self.w = Parameter(ones((1, dimensions)))

    def get_weights(self):
        return self.w

    def forward(self, x):
        return tensordot(x.reshape(-1), self.w.reshape(-1), dims=1).reshape(1)

    def get_prediction(self, x):
        score = self(x)
        return 1 if score.item() >= 0 else -1
```
- **Dòng 42:** `super(PerceptronModel, self).__init__()` — bắt buộc gọi khởi tạo lớp cha `nn.Module` trước khi gán bất kỳ `Parameter` hay lớp con nào để PyTorch đăng ký chúng vào bảng tham số của mô hình.
- **Dòng 45:** `self.w = Parameter(ones((1, dimensions)))` — khởi tạo vector trọng số toàn số `1` có shape `(1, d)` và bọc bằng `Parameter` để `autograder.py` nhận diện được trọng số của mô hình.
- **Dòng 65:** `tensordot(x.reshape(-1), self.w.reshape(-1), dims=1).reshape(1)`
  - *Theo dõi shape:* `x` từ `DataLoader(batch_size=1)` có shape `(1, d)`, còn `self.w` là `(1, d)`. Dùng `.reshape(-1)` duỗi cả hai về vector 1D `(d,)` để `tensordot(..., dims=1)` tính đúng tích vô hướng scalar `()`, sau đó `.reshape(1)` trả về tensor 1 phần tử shape `(1,)` khớp yêu cầu API.
- **Dòng 74 & 77:** `score = self(x)` gọi gián tiếp `forward(x)` qua hook của `nn.Module`; `score.item()` trích số float thuần Python để so sánh `>= 0` và trả về số nguyên Python `1` hoặc `-1`.

**2. Vòng lặp huấn luyện — [`machinelearning/train.py`](machinelearning/train.py) (dòng 22–43):**
```python
def train_perceptron(model, dataset):
    with no_grad():
        dataloader = DataLoader(dataset, batch_size=1, shuffle=True)
        while True:
            converged = True
            for batch in dataloader:
                x = batch['x']
                y = batch['label']
                if model.get_prediction(x) != y.item():
                    model.w += y * x
                    converged = False
            if converged:
                break
```
- **Dòng 31 (`with no_grad():`):** **Bắt buộc!** Vì `model.w` là một leaf `Parameter` có `requires_grad=True`, nếu thực hiện phép cộng tại chỗ (`+=`) ở dòng 40 bên ngoài `no_grad()`, PyTorch sẽ báo `RuntimeError` do sửa trực tiếp biến đang theo dõi đạo hàm.
- **Dòng 32:** `batch_size=1` (cập nhật ngay sau từng mẫu sai — *online update*) và `shuffle=True` (xáo trộn thứ tự mẫu mỗi epoch giúp hội tụ nhanh và tránh chu kỳ lặp xấu).
- **Dòng 34–43:** Đầu mỗi epoch giả định `converged = True`. Nếu bất kỳ mẫu nào bị đoán sai (`model.get_prediction(x) != y.item()`), cập nhật `model.w += y * x` (broadcasting `(1,)` với `(1, d)` ra `(1, d)`) và hạ cờ `converged = False`. Khi đi hết trọn một epoch mà không còn mẫu nào sai (`converged == True`), thoát vòng lặp — đảm bảo accuracy đạt **100%**.

---

## 2.2. Q2 — Hồi Quy Phi Tuyến Xấp Xỉ $\sin(x)$ (`RegressionModel`, `regression_loss`, `train_regression`)

### Dữ liệu & Kiến trúc
- **`RegressionDataset` (`backend.py`):** 200 điểm $x$ trải đều trên $[-2\pi, 2\pi]$, nhãn $y = \sin(x) \in [-1, 1]$.
- **Kiến trúc MLP 3 tầng (`1 → 128 → 128 → 1`):**
  - Tổng số tham số: $(1 \times 128 + 128) + (128 \times 128 + 128) + (128 \times 1 + 1) = 256 + 16{,}512 + 129 = \mathbf{16{,}897}$ tham số.
  - Hai tầng ẩn 128 nơ-ron + ReLU đủ dư sức tạo ra đường gấp khúc cực mịn ôm sát hai chu kỳ đầy đủ của sóng sin.

### Code thực tế & Giải thích từng dòng

**1. Mô hình — [`machinelearning/models.py`](machinelearning/models.py) (dòng 81–110):**
```python
class RegressionModel(Module):
    def __init__(self):
        super().__init__()
        self.layer1 = Linear(1, 128)
        self.layer2 = Linear(128, 128)
        self.layer3 = Linear(128, 1)

    def forward(self, x):
        x = relu(self.layer1(x))
        x = relu(self.layer2(x))
        return self.layer3(x)
```
- **Theo dõi shape qua `forward`:**
  - Đầu vào `x`: `(B, 1)`
  - Sau `relu(self.layer1(x))`: `(B, 128)` (phi tuyến lần 1)
  - Sau `relu(self.layer2(x))`: `(B, 128)` (phi tuyến lần 2)
  - Sau `self.layer3(x)`: `(B, 1)` (**tuyệt đối không gắn `relu`** vì đầu ra $\sin(x)$ cần nhận cả giá trị âm trong $[-1, 0)$).

**2. Hàm mất mát — [`machinelearning/losses.py`](machinelearning/losses.py) (dòng 3–14):**
```python
def regression_loss(y_pred, y):
    return mse_loss(y_pred, y)
```
- `mse_loss(y_pred, y)` tính $\frac{1}{B}\sum_{i=1}^B (\hat{y}_i - y_i)^2$ và trả về 1 tensor scalar liên kết với đồ thị Autograd.

**3. Vòng lặp huấn luyện — [`machinelearning/train.py`](machinelearning/train.py) (dòng 46–77):**
```python
def train_regression(model, dataset):
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    while True:
        total_loss = 0.0
        num_batches = 0
        for batch in dataloader:
            x = batch['x']
            y = batch['label']
            optimizer.zero_grad()
            loss = regression_loss(model(x), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            num_batches += 1
        if total_loss / num_batches < 0.002:
            break
```
- **Dòng 62–63:** Với 200 mẫu, `batch_size=32` tạo ra $\lceil 200/32 \rceil = 7$ mini-batch mỗi epoch; `Adam` với `lr=0.01` khá nhanh cho bài toán 1D trơn.
- **Dòng 70–73:** Đúng 4 lệnh cốt lõi của PyTorch (`zero_grad → forward+loss → backward → step`).
- **Dòng 74 (`loss.item()`):** Rất quan trọng về bộ nhớ! Nếu viết nhầm `total_loss += loss` (giữ nguyên tensor có đồ thị), Python sẽ giữ toàn bộ đồ thị Autograd của mọi batch trong RAM gây rò rỉ bộ nhớ; `.item()` chỉ lấy số `float` thuần.
- **Dòng 76:** Dừng khi MSE trung bình `< 0.002` — chặt hơn 10 lần so với ngưỡng chấm điểm `<= 0.02` của `autograder.py`, đảm bảo đường cong xấp xỉ cực mượt.

![Đường cong xấp xỉ sin(x) của Q2 RegressionModel](experiments/figures/p5_sin_regression.png)

---

## 2.3. Q3 — Phân Loại Chữ Số Viết Tay MNIST (`DigitClassificationModel`, `digitclassifier_loss`, `train_digitclassifier`)

### Dữ liệu & Kiến trúc
- **`DigitClassificationDataset` (`backend.py`):** Ảnh xám $28 \times 28$ làm phẳng thành vector 784 chiều (`0.0` đến `1.0`), chia thành **60.000** ảnh train, **5.000** ảnh dev (`test_images[0::2]`) và **5.000** ảnh test (`test_images[1::2]`). Nhãn `y` là vector one-hot 10 chiều.
- **Kiến trúc hình phễu (`784 → 256 → 128 → 10`):**
  - Số tham số: $(784\times 256 + 256) + (256\times 128 + 128) + (128\times 10 + 10) = 200{,}960 + 32{,}896 + 1{,}290 = \mathbf{235{,}146}$ tham số.

### Code thực tế & Giải thích từng dòng

**1. Mô hình — [`machinelearning/models.py`](machinelearning/models.py) (dòng 112–156):**
```python
class DigitClassificationModel(Module):
    def __init__(self):
        super().__init__()
        input_size = 28 * 28
        output_size = 10
        self.layer1 = Linear(input_size, 256)
        self.layer2 = Linear(256, 128)
        self.layer3 = Linear(128, output_size)

    def forward(self, x):
        x = relu(self.layer1(x))
        x = relu(self.layer2(x))
        return self.layer3(x)
```
- **Theo dõi shape:** `(B, 784) → (B, 256) → (B, 128) → (B, 10)` (**raw logits**, không gọi `softmax`).

**2. Hàm mất mát — [`machinelearning/losses.py`](machinelearning/losses.py) (dòng 18–32):**
```python
def digitclassifier_loss(y_pred, y):
    return cross_entropy(y_pred, y)
```

**3. Vòng lặp huấn luyện — [`machinelearning/train.py`](machinelearning/train.py) (dòng 80–97):**
```python
def train_digitclassifier(model, dataset):
    model.train()
    dataloader = DataLoader(dataset, batch_size=128, shuffle=True)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    while True:
        for batch in dataloader:
            x = batch['x']
            y = batch['label']
            optimizer.zero_grad()
            loss = digitclassifier_loss(model(x), y)
            loss.backward()
            optimizer.step()
        if dataset.get_validation_accuracy() >= 0.978:
            break
```
- **Dòng 84 (`model.train()`):** Chuyển mô hình sang chế độ huấn luyện.
- **Dòng 86–87:** `batch_size=128` giúp 60.000 ảnh chạy hết 1 epoch chỉ trong ~469 bước cập nhật (nhanh hơn nhiều so với `batch_size=32`), và `lr=0.001` là tốc độ học tiêu chuẩn của Adam cho mạng phân loại ảnh.
- **Dòng 96 (`>= 0.978`):** Áp dụng **Early Stopping** trên tập validation (5.000 ảnh `0::2`) với biên an toàn cao hơn ngưỡng test `0.97` của `autograder.py` (`+0.8%`), giúp dừng ngay khi đạt độ chính xác cao mà không tốn thêm thời gian chạy dư.

---

## 2.4. Q4 — Nhận Diện Ngôn Ngữ Bằng RNN (`LanguageIDModel`, `languageid_loss`, `train_languageid`)

### Dữ liệu & Kiến trúc RNN
- **`LanguageIDDataset` (`backend.py`, nguồn `lang_id.npz`):** 5 ngôn ngữ `["English", "Spanish", "Finnish", "Dutch", "Polish"]`, bảng chữ cái ghép chung gồm `num_chars = 47` ký tự mã hóa one-hot.
- Các từ được gom nhóm theo đúng độ dài $L$ (*length bucketing*) để mọi từ trong cùng một mini-batch đều có chung chiều dài $L$ mà không cần padding phức tạp (riêng hàm `_encode` trong `backend.py` đệm lên độ dài 10 nếu độ dài `len == 1`; lưu ý thêm dòng 437 `backend.py` gọi `self._predict()` mặc định với `split='test'`).
- **Công thức hồi quy (Weight Sharing qua thời gian):**
  $$h_0 = \text{ReLU}(W_x x_0 + b_x)$$
  $$h_t = \text{ReLU}(W_x x_t + W_h h_{t-1} + b) \qquad (t = 1, \dots, L-1)$$
  $$\text{logits} = W_{\text{out}} h_{L-1} + b_{\text{out}}$$
  Vì **cùng một bộ trọng số** `self.x_layer` ($47 \to 256$) và `self.h_layer` ($256 \to 256$) được dùng lặp lại cho mọi bước $t$, mô hình đọc được từ dài 2 ký tự lẫn từ dài 20 ký tự, đồng thời học được các quy luật hậu tố/tiền tố đặc trưng của từng ngôn ngữ (như `-ing`, `-ción`, `-nen`, `-ijk`, `-ski`).

### Code thực tế & Giải thích từng dòng

**1. Mô hình — [`machinelearning/models.py`](machinelearning/models.py) (dòng 159–219):**
```python
class LanguageIDModel(Module):
    def __init__(self):
        self.num_chars = 47
        self.languages = ["English", "Spanish", "Finnish", "Dutch", "Polish"]
        super(LanguageIDModel, self).__init__()
        self.hidden_size = 256
        self.x_layer = Linear(self.num_chars, self.hidden_size)
        self.h_layer = Linear(self.hidden_size, self.hidden_size)
        self.out_layer = Linear(self.hidden_size, len(self.languages))

    def forward(self, xs):
        h = relu(self.x_layer(xs[0]))
        for x in xs[1:]:
            h = relu(self.x_layer(x) + self.h_layer(h))
        return self.out_layer(h)
```
- **Dòng 179–181:** Ba lớp tuyến tính tạo nên toàn bộ RNN:
  - `x_layer`: biến ký tự one-hot `(B, 47)` thành vector ẩn `(B, 256)`.
  - `h_layer`: chuyển trạng thái trí nhớ cũ `h` `(B, 256)` sang bước thời gian mới `(B, 256)`.
  - `out_layer`: chiếu trạng thái ẩn cuối cùng `(B, 256)` thành 5 điểm logit `(B, 5)`.
- **Dòng 215–217:**
  - Ký tự đầu tiên `xs[0]` (shape `(B, 47)`) chỉ đi qua `self.x_layer` vì chưa có quá khứ $h_{-1}$.
  - Vòng lặp `for x in xs[1:]:` chạy tuần tự từ ký tự thứ 2 tới ký tự cuối; nếu từ chỉ có 1 ký tự ($L=1$, trường hợp `(1,1)` và `(2,1)` mà `autograder.py` test gradient!), `xs[1:]` rỗng nên vòng `for` bỏ qua an toàn và `out_layer(h)` vẫn chạy chuẩn xác!
  - *(Chú ý cơ chế BPTT — Backpropagation Through Time):* Trong khi vòng lặp chạy $L$ bước, PyTorch tự động "mở cuộn" (*unroll*) đồ thị Autograd dài $L$ nút và cộng dồn đạo hàm của mọi bước $t = 0 \dots L-1$ về chung `x_layer.weight.grad` và `h_layer.weight.grad`.

**2. Hàm mất mát — [`machinelearning/losses.py`](machinelearning/losses.py) (dòng 35–50):**
```python
def languageid_loss(y_pred, y):
    return cross_entropy(y_pred, y)
```

**3. Vòng lặp huấn luyện — [`machinelearning/train.py`](machinelearning/train.py) (dòng 100–127):**
```python
def train_languageid(model, dataset):
    model.train()
    dataloader = DataLoader(dataset, batch_size=64, shuffle=True)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    while True:
        for batch in dataloader:
            x = movedim(batch['x'], 1, 0)
            y = batch['label']
            optimizer.zero_grad()
            loss = languageid_loss(model(x), y)
            loss.backward()
            optimizer.step()
        if dataset.get_validation_accuracy() >= 0.85:
            break
```
- **Dòng 120 (`x = movedim(batch['x'], 1, 0)`):** **Điểm mấu chốt dễ sai nhất của Q4!**
  - `DataLoader` luôn xếp batch theo trục 0 nên `batch['x']` có shape **`(B, L, 47)`**.
  - Nhưng `LanguageIDModel.forward(xs)` lặp `for x in xs[1:]:` dọc theo **trục 0** — tức đòi hỏi trục 0 là độ dài chuỗi `L`, trục 1 là `B`.
  - `movedim(batch['x'], 1, 0)` đưa trục `1` (`L`) lên vị trí `0`: **`(B, L, 47)` $\longrightarrow$ `(L, B, 47)`**. Lúc này `xs[t]` có shape `(B, 47)`, cho phép xử lý song song toàn bộ 64 từ tại vị trí ký tự thứ $t$.
- **Dòng 126:** Dừng khi accuracy đạt `>= 0.85` (ngưỡng `autograder.py` là `>= 0.81`).

---

## 2.5. Q5 — Tích Chập 2D Vector Hóa (`Convolve`, `DigitConvolutionalModel`, `Train_DigitConvolution`)

### Lý thuyết CNN & Công thức Tích chập 2D
Trong xử lý ảnh, một MLP thông thường phải làm phẳng ảnh $28 \times 28$ thành 784 con số rời rạc — đánh mất toàn bộ quan hệ "pixel nào nằm cạnh pixel nào". **Mạng Tích chập (CNN)** khắc phục bằng cách trượt một **bộ lọc (kernel / filter)** nhỏ $K \in \mathbb{R}^{k_h \times k_w}$ (ví dụ $3 \times 3$) trên toàn bộ ảnh 2D $I \in \mathbb{R}^{H \times W}$:

- **Kích thước đầu ra (không padding, stride = 1):**
  $$H_{\text{out}} = H - k_h + 1, \qquad W_{\text{out}} = W - k_w + 1$$
  Với ảnh MNIST $28 \times 28$ và kernel $3 \times 3$ $\implies$ bản đồ đặc trưng kích thước $26 \times 26$.
- **Giá trị tại tọa độ $(r, c)$ (cross-correlation 2D):**
  $$O[r, c] = \sum_{i=0}^{k_h - 1} \sum_{j=0}^{k_w - 1} I[r + i,\, c + j] \cdot K[i, j]$$

### Nghệ thuật Đảo Vòng Lặp để Vector Hóa trong `Convolve`

**1. Hàm `Convolve` — [`machinelearning/models.py`](machinelearning/models.py) (dòng 222–249):**
```python
def Convolve(input: tensor, weight: tensor):
    input_tensor_dimensions = input.shape
    weight_dimensions = weight.shape
    Output_Tensor = tensor(())
    out_h = input_tensor_dimensions[0] - weight_dimensions[0] + 1
    out_w = input_tensor_dimensions[1] - weight_dimensions[1] + 1
    Output_Tensor = zeros((out_h, out_w))
    for i in range(weight_dimensions[0]):
        for j in range(weight_dimensions[1]):
            Output_Tensor = Output_Tensor + input[i:i + out_h, j:j + out_w] * weight[i, j]
    return Output_Tensor
```
- **Giải thích từng dòng:**
  - **Dòng 242–244:** Tính kích thước đầu ra `(out_h, out_w)` và khởi tạo `Output_Tensor = zeros((out_h, out_w))`.
  - **Dòng 245–247:** Thay vì lặp theo $(r, c) \in [0, H_{\text{out}}) \times [0, W_{\text{out}})$ (tốn $26 \times 26 = 676$ lần lặp Python cho ảnh nhỏ, hay $254 \times 254 = 64{,}516$ lần lặp cho ảnh `256x256`), ta **đảo vòng lặp ra ngoài theo $(i, j)$ của kernel** ($3 \times 3 = 9$ vòng lặp duy nhất!).
  - Với mỗi cặp độ lệch $(i, j)$ của kernel, lát cắt `input[i : i + out_h, j : j + out_w]` chính là ma trận có shape `(out_h, out_w)` chứa đồng thời tất cả các phần tử $I[r + i, c + j]$ ứng với mọi $(r, c)$. Nhân cả ma trận này với vô hướng `weight[i, j]` rồi cộng dồn vào `Output_Tensor` giúp PyTorch thực thi ở tầng C++/SIMD cực nhanh mà **vẫn bảo toàn nguyên vẹn đồ thị Autograd** (lưu ý dùng `Output_Tensor = Output_Tensor + ...` thay vì `+=` để tránh lỗi in-place trên autograd!).

**2. Mô hình CNN — [`machinelearning/models.py`](machinelearning/models.py) (dòng 252–288):**
```python
class DigitConvolutionalModel(Module):
    def __init__(self):
        super().__init__()
        output_size = 10

        self.convolution_weights = Parameter(ones((3, 3)))
        self.layer1 = Linear(26 * 26, 128)
        self.layer2 = Linear(128, output_size)

    def forward(self, x):
        x = x.reshape(len(x), 28, 28)
        x = stack(
            list(map(lambda sample: Convolve(sample, self.convolution_weights), x))
        )
        x = x.flatten(start_dim=1)
        x = relu(self.layer1(x))
        return self.layer2(x)
```
- **Theo dõi shape qua từng dòng `forward`:**
  - Đầu vào `x`: `(B, 784)`
  - **Dòng 280:** `x.reshape(len(x), 28, 28)` khôi phục lưới ảnh 2D `(B, 28, 28)`.
  - **Dòng 281–283:** `map(lambda sample: Convolve(sample, self.convolution_weights), x)` chạy tích chập 2D cho từng ảnh `(28, 28)` ra `(26, 26)`, sau đó `stack(...)` gộp lại thành tensor `(B, 26, 26)`.
  - **Dòng 284:** `x.flatten(start_dim=1)` duỗi hai chiều không gian `(26, 26)` thành vector `676` trong khi giữ nguyên chiều batch `0` $\implies$ `(B, 676)`.
  - **Dòng 286–287:** Qua `Linear(676, 128) + ReLU` rồi `Linear(128, 10)` ra raw logits `(B, 10)`.
- **Dataset nhỏ (`DigitClassificationDataset2`):** Chỉ có **200 train / 50 dev / 50 test**, nhằm minh họa CNN có thể học đặc trưng biên cạnh cơ bản trên dữ liệu rất ít.

**3. Hàm mất mát (`losses.py` dòng 53–67) & Vòng lặp huấn luyện (`train.py` dòng 131–148):**
```python
def digitconvolution_Loss(y_pred, y):
    return cross_entropy(y_pred, y)
```
```python
def Train_DigitConvolution(model, dataset):
    model.train()
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
    optimizer = optim.Adam(model.parameters(), lr=0.005)
    for _ in range(30):
        for batch in dataloader:
            x = batch['x']
            y = batch['label']
            optimizer.zero_grad()
            loss = digitconvolution_Loss(model(x), y)
            loss.backward()
            optimizer.step()
        if dataset.get_validation_accuracy() >= 0.88:
            break
```
- **Dòng 138–139:** Dùng `lr = 0.005` và giới hạn cứng `for _ in range(30):` (vì tập train chỉ 200 ảnh rất dễ overfit nếu chạy vô hạn; nếu chạm sớm `val_acc >= 0.88` thì dừng ngay, vượt xa ngưỡng test `0.80` của `autograder.py`).

---

## 2.6. Q6 — Causal Self-Attention & Khung Kiến trúc GPT Mini

### Lý thuyết Scaled Dot-Product Causal Self-Attention
Cho chuỗi đầu vào gồm $T$ token, mỗi token biểu diễn bởi vector $C$ chiều: $X \in \mathbb{R}^{B \times T \times C}$ ($C = \text{layer\_size}$).

1. **Tạo ba vai trò Query, Key, Value:**
   $$Q = X W_Q + b_Q, \qquad K = X W_K + b_K, \qquad V = X W_V + b_V \qquad \in \mathbb{R}^{B \times T \times C}$$
   - **Query ($Q$):** "Tôi (token hiện tại) đang tìm loại thông tin gì?"
   - **Key ($K$):** "Tôi (token ứng viên) đang mang thông tin gì để khớp với câu hỏi?"
   - **Value ($V$):** "Đây là nội dung thực tế tôi cung cấp nếu được chú ý tới."
2. **Ma trận điểm tương đồng chuẩn hóa (Scaled Dot-Product):**
   $$M_{\text{raw}} = \frac{Q K^\top}{\sqrt{C}} \in \mathbb{R}^{B \times T \times T}$$
   *Tại sao phải chia $\sqrt{C}$?* Nếu các phần tử của $q_i, k_j$ độc lập có trung bình $0$, phương sai $1$, thì phương sai của tích vô hướng $q_i^\top k_j = \sum_{d=1}^C q_{id} k_{jd}$ đúng bằng $C$. Khi $C$ lớn (ví dụ $C = 256, 512$), điểm số quá lớn đẩy Softmax thành gần như one-hot `[0, 0, 1, 0]` làm đạo hàm gần như bằng $0$. Chia cho $\sqrt{C}$ kéo phương sai trở lại đúng $1$.
3. **Che nhân quả (Causal Masking):**
   Trong bài toán sinh ngôn ngữ (GPT), token ở vị trí $t$ chỉ được nhìn các vị trí quá khứ và hiện tại ($j \le t$), **tuyệt đối không được nhìn trộm tương lai ($j > t$)**. Ta gán mọi phần tử tam giác trên ($j > t$) bằng $-\infty$ trước khi đi qua Softmax:
   $$W_{\text{attn}} = \text{Softmax}\big(M_{\text{masked}}, \text{dim}=-1\big)$$
   Vì $e^{-\infty} = 0$, trọng số chú ý tới tương lai bằng $0$ tuyệt đối, còn tổng mỗi hàng $t$ (trên $j \le t$) đúng bằng $1$.
4. **Tổng hợp có trọng số:**
   $$\text{Out} = W_{\text{attn}} V \in \mathbb{R}^{B \times T \times C}$$

### Code thực tế & Giải phẫu từng dòng `Attention`

**[`machinelearning/models.py`](machinelearning/models.py) (dòng 290–333):**
```python
class Attention(Module):
    def __init__(self, layer_size, block_size):
        super().__init__()
        self.k_layer = Linear(layer_size, layer_size)
        self.q_layer = Linear(layer_size, layer_size)
        self.v_layer = Linear(layer_size, layer_size)

        # Masking part of attention layer
        self.register_buffer(
            "mask",
            tril(ones(block_size, block_size)).view(1, 1, block_size, block_size),
        )

        self.layer_size = layer_size

    def forward(self, input):
        B, T, C = input.size()

        q = self.q_layer(input)
        k = self.k_layer(input)
        v = self.v_layer(input)
        M = matmul(q, movedim(k, 1, 2)) / (self.layer_size ** 0.5)
        M = M.masked_fill(self.mask[:, :, :T, :T] == 0, float('-inf'))[0]
        return matmul(softmax(M, dim=-1), v)
```
- **Dòng 304–307 (`register_buffer`):** `tril(ones(block_size, block_size))` tạo ma trận tam giác dưới gồm các số `1` ở $j \le i$ và `0` ở $j > i$, rồi `.view(1, 1, block_size, block_size)` đưa về 4D. `register_buffer` báo cho PyTorch biết `mask` là hằng số đi theo mô hình (được lưu vào `state_dict` và chuyển GPU cùng mô hình) nhưng **không** được `optimizer` cập nhật.
- **Dòng 327–329:** Chiếu `input` `(B, T, C)` thành `q`, `k`, `v` đều có shape `(B, T, C)`.
- **Dòng 330:** `movedim(k, 1, 2)` chuyển vị hai chiều cuối của `k` từ `(B, T, C)` thành `(B, C, T)`. Phép nhân ma trận theo batch `matmul(q, k^T)` cho `M` có shape `(B, T, T)`, sau đó chia cho `self.layer_size ** 0.5` ($\sqrt{C}$).
- **Dòng 331 (`M = M.masked_fill(self.mask[:, :, :T, :T] == 0, float('-inf'))[0]`):**
  - *Giải phẫu chuẩn xác (đã chạy kiểm chứng trực tiếp bằng PyTorch):*
    - `M` có shape **`(B, T, T)`** (3D), còn `self.mask[:, :, :T, :T]` có shape **`(1, 1, T, T)`** (4D).
    - Khi gọi `M.masked_fill(...)`, quy tắc broadcasting từ phải sang trái mở rộng kết quả thành **`(1, B, T, T)`**.
    - Do đó `[0]` **chỉ cắt bỏ chiều singleton `1` ở trục 0**, trả về đúng shape **`(B, T, T)`** và **giữ nguyên riêng biệt ma trận attention cho từng mẫu $b = 0 \dots B-1$** trong batch (đã kiểm chứng với `B=8`: `out[0].shape == (8, T, T)` và `sample0 != sample1`).
    - *(Lưu ý kỹ thuật: trong code sản phẩm thực tế, viết `self.mask[0, 0, :T, :T]` sẽ gọn hơn vì broadcast trực tiếp `(T, T)` vào `(B, T, T)` mà không phải nâng lên 4D rồi `[0]` xuống 3D.)*
- **Dòng 332:** `softmax(M, dim=-1)` chuẩn hóa xác suất dọc theo **chiều cuối cùng** (`dim=-1`, tức tổng theo từng hàng $j = 0 \dots T-1$ bằng 1), sau đó nhân với `v` `(B, T, C)` thu về đầu ra `(B, T, C)`.

![Biểu đồ nhiệt ma trận Causal Attention Q6](experiments/figures/p5_attention_matrix_heatmap.png)

---

## 2.7. Q7 (0 điểm) — `gpt_model.py` & `chargpt.py`: Lắp `Attention` Thành `Character-GPT`

**Character-GPT** là phiên bản rút gọn từ repo [`minGPT`](https://github.com/karpathy/minGPT) của **Andrej Karpathy**, được CS188 đưa vào làm câu Q7 (0 điểm, không chấm trong `autograder.py`) nhằm giúp bạn tự tay lắp khối `Attention` (Q6) thành một mô hình sinh văn bản kiểu GPT chạy được ngay trên CPU.

### 1. Bài toán Mô hình Ngôn ngữ Mức Ký Tự (Character-Level Language Modeling)
- Các LLM lớn (GPT-4, Gemini) tách văn bản thành các mảnh từ (*subword / BPE tokens*) với từ điển 50.000–250.000 token — quá nặng cho CPU.
- `Character-GPT` đơn giản hóa bằng cách coi **mỗi ký tự đơn lẻ** (`'a'`, `'b'`, `'P'`, `' '`, `'\n'`, `','`...) là **1 token**, nên kích thước từ điển `vocab_size` chỉ khoảng ~65–95 ký tự!
- **Nhiệm vụ duy nhất của GPT:** Cho một chuỗi ký tự tiền tố $c_0, c_1, \dots, c_{t-1}$, hãy dự đoán phân phối xác suất cho ký tự kế tiếp $c_t$:
  $$P(c_t \mid c_0, c_1, \dots, c_{t-1})$$
  Khi lặp lại quá trình *dự đoán 1 ký tự → nối vào cuối chuỗi → dự đoán tiếp* hàng trăm lần (**sinh tự hồi quy — Autoregressive Generation**), mô hình có thể viết ra cả đoạn văn/kịch Shakespeare mới hoàn toàn!

---

### 2. Giải phẫu `Transformer_Block` & `Character_GPT` — [`machinelearning/gpt_model.py`](machinelearning/gpt_model.py) (dòng 23–110)

```python
class Transformer_Block(nn.Module):
    def __init__(self, n_embd, block_size):
        super().__init__()
        self.attn_block = Attention(n_embd, block_size)
        self.norm_1 = nn.LayerNorm(n_embd)
        self.linear_1 = nn.Linear(n_embd, n_embd)
        self.norm_2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = self.norm_1(x + self.attn_block(x))
        x = self.norm_2(x + F.relu(self.linear_1(x)))
        return x
```
**6 bước chính xác trong một `Transformer_Block` (khớp từng bước với đề CS188):**
1. Gọi `self.attn_block(x)`: Các token trong chuỗi trao đổi thông tin ngữ cảnh với nhau (chỉ nhìn quá khứ nhờ Causal Mask).
2. Cộng kết nối dư `x + self.attn_block(x)` (**Residual / Skip Connection**): Giữ lại thông tin gốc của token và tạo "đường cao tốc" cho gradient chảy thẳng từ tầng trên xuống tầng dưới mà không bị triệt tiêu dù xếp chồng 6 tầng.
3. Chuẩn hóa `self.norm_1(...)` (**`nn.LayerNorm(n_embd)`**): Chuẩn hóa từng vector token theo chiều `n_embd` về trung bình $0$, phương sai $1$ (kèm tham số scale $\gamma$, shift $\beta$ học được) giúp biên độ tín hiệu ổn định.
4. Áp dụng biến đổi phi tuyến theo từng vị trí `F.relu(self.linear_1(x))`: Mỗi token tự "suy ngẫm" và trích xuất đặc trưng phi tuyến từ ngữ cảnh vừa thu gom ở bước Attention.
5. Cộng kết nối dư lần 2: `x + F.relu(self.linear_1(x))`.
6. Chuẩn hóa lần 2: `self.norm_2(...)`.

> **So sánh tinh tế với GPT-2 thật & Thí nghiệm H2:** Phiên bản CS188 tối giản 3 chi tiết so với GPT-2 đầy đủ: (i) dùng 1 đầu chú ý (*Single-head Attention*) thay vì *Multi-head*, (ii) dùng 1 lớp `Linear(C, C) + ReLU` thay vì mạng FFN 2 lớp mở rộng $4C$, và (iii) **chưa cộng thêm Positional Embedding** (`pos_emb`) — chi tiết này đã được bổ sung hoàn chỉnh trong `CharAttentionLM` ở Thí nghiệm H2 (Chương 3)!

```python
class Character_GPT(nn.Module):
    def __init__(self, block_size, n_embd, n_layer, vocab_size):
        super().__init__()
        self.block_size = block_size
        self.embed = nn.Embedding(vocab_size, n_embd)
        self.transformer_blocks = nn.ModuleList(
            [Transformer_Block(n_embd, block_size) for _ in range(n_layer)]
        )
        self.norm = nn.LayerNorm(n_embd)
        self.output_layer = nn.Linear(n_embd, vocab_size, bias=False)

    def get_loss(self, input, target):
        output = self(input)
        return F.cross_entropy(output.view(-1, output.size(-1)), target.view(-1), ignore_index=-1)

    def forward(self, input):
        b, t = input.size()
        assert t <= self.block_size, f"Cannot forward sequence of length {t}, block size is only {self.block_size}"
        x = self.embed(input)
        for block in self.transformer_blocks:
            x = block(x)
        x = self.norm(x)
        logits = self.output_layer(x)
        return logits

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx if idx.size(1) <= self.block_size else idx[:, -self.block_size:]
            logits = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx
```

**Theo dõi kích thước Tensor xuyên suốt `Character_GPT` (với cấu hình của `chargpt.py`: `B=500, T=10, C=100, n_layer=6, V=vocab_size`):**
```text
input: (500, 10) [số nguyên chỉ số ký tự]
  │
  ▼ self.embed(input)                 --> Tra bảng Embedding: biến mỗi số nguyên thành vector 100 chiều
x:     (500, 10, 100)
  │
  ▼ for block in transformer_blocks:  --> Đi tuần tự qua 6 khối Transformer_Block (nn.ModuleList)
x:     (500, 10, 100)
  │
  ▼ self.norm(x)                      --> Chuẩn hóa LayerNorm cuối cùng
  ▼ self.output_layer(x)              --> Chiếu tuyến tính (không bias, không softmax!) về V lớp
logits:(500, 10, V)
  │
  ▼ get_loss(): view(-1, V) & view(-1)
(5000, V) vs target (5000,)           --> F.cross_entropy tính trung bình trên cả 500 x 10 = 5.000 dự đoán cùng lúc!
```

- **Tại sao bắt buộc dùng `nn.ModuleList` (dòng 51)?** Nếu dùng `list` Python thường, PyTorch **không** nhận diện các `Transformer_Block` bên trong là tham số của `Character_GPT` khi gọi `model.parameters()`, khiến chúng đứng im không bao giờ được học!
- **Cơ chế sinh văn bản tự hồi quy `generate(idx, max_new_tokens)` (dòng 86–110):**
  1. `@torch.no_grad()`: Tắt hoàn toàn Autograd khi sinh chữ (không lưu đồ thị, tiết kiệm RAM).
  2. **Dòng 94 (`idx_cond`):** Nếu chuỗi hiện tại đã dài hơn `block_size = 10` (ví dụ sau khi sinh thêm 50 ký tự), ta **cắt cửa sổ trượt** lấy đúng 10 ký tự cuối cùng `idx[:, -self.block_size:]` để không vi phạm `assert t <= self.block_size` và vừa khít ma trận `mask` của `Attention`.
  3. **Dòng 96 & 98 (`logits[:, -1, :]`):** Mô hình xuất logits cho cả `T` vị trí `(B, T, V)`, nhưng ta chỉ lấy **vị trí cuối cùng `-1`** — đó chính là phân phối dự đoán cho ký tự tiếp theo, shape `(B, V)`.
  4. **Dòng 102 & 105 (`F.softmax` → `torch.multinomial`):** Chuyển logits thành xác suất, rồi **bốc thăm ngẫu nhiên theo xác suất** (ví dụ `'e'` 60%, `'a'` 25%, `'i'` 15%) thay vì luôn lấy `argmax` — giúp văn bản sinh ra tự nhiên, đa dạng, không bị lặp vòng vô hạn.
  5. **Dòng 108 (`torch.cat((idx, idx_next), dim=1)`):** Nối ký tự vừa sinh vào cuối chuỗi `idx` để làm đầu vào cho vòng lặp kế tiếp.

---

### 3. Giải phẫu toàn bộ [`machinelearning/chargpt.py`](machinelearning/chargpt.py) (dòng 19–112)

#### A. Bộ dữ liệu trượt cửa sổ `CharDataset` (dòng 19–43)
```python
class CharDataset(Dataset):
    def __init__(self, data):
        self.block_size = 10
        chars = sorted(list(set(data)))
        self.index2char = { i:ch for i,ch in enumerate(chars) }
        self.char2index = { ch:i for i,ch in enumerate(chars) }
        vocab_size = len(chars)
        self.vocab_size = vocab_size
        self.data = data

    def __len__(self):
        return len(self.data) - self.block_size

    def __getitem__(self, idx):
        chunk = self.data[idx:idx + self.block_size + 1]
        dix = [self.char2index[s] for s in chunk]
        x = torch.tensor(dix[:-1], dtype=torch.long)
        y = torch.tensor(dix[1:], dtype=torch.long)
        return x, y
```
- **Dòng 25–28:** Quét toàn bộ văn bản `data`, lọc tập ký tự duy nhất rồi sắp xếp cố định (`sorted(list(set(data)))`) để xây 2 từ điển chuyển đổi qua lại giữa ký tự và số nguyên: `char2index` (mã hóa đầu vào) và `index2char` (giải mã lúc in kết quả).
- **Dòng 32–33 (`__len__`):** Trả về `len(self.data) - self.block_size` để mọi chỉ số `idx` hợp lệ đều cắt đủ `block_size + 1 = 11` ký tự mà không bị hụt ở cuối tệp.
- **Dòng 35–43 (`__getitem__` — Kỹ thuật dịch phải 1 ký tự / Next-Token Shifting):**
  Giả sử `chunk = "Pacman eats"` (độ dài `11`):
  - `x = dix[:-1]` tương ứng **`"Pacman eat"`** (10 ký tự đầu: chỉ số `0..9`).
  - `y = dix[1:]` tương ứng **`"acman eats"`** (10 ký tự dịch sang phải 1 bước: chỉ số `1..10`).
  - Nhờ **Causal Mask** che tam giác trên trong `Attention`, chỉ qua **1 lần chạy duy nhất**, mẫu `(x, y)` này dạy mô hình đồng thời **10 bài toán dự đoán**:
    - `"P"` $\to$ `'a'`
    - `"Pa"` $\to$ `'c'`
    - `"Pac"` $\to$ `'m'`
    - ...
    - `"Pacman eat"` $\to$ `'s'`!

#### B. Hàm huấn luyện 1 bước & Vòng lặp chính trong `chargpt.py` (dòng 47–112)
```python
def train_single_iteration(model, data_iter):
    try:
        batch = next(data_iter)
    except StopIteration:
        data_iter = iter(train_loader)
        batch = next(data_iter)
    batch = [t for t in batch]
    x, y = batch

    # forward the model
    loss = model.get_loss(x, y)

    # backprop and update the parameters
    model.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
```
```python
if __name__ == '__main__':
    learning_rate = 0.0004
    num_iterations = 10000
    batch_size = 500
    checkpoint = 100
    context = "Pacman"
    layer_size = 100
    n_layer = 6

    text = open('input.txt', 'r').read()
    train_dataset = CharDataset(text)

    train_loader = DataLoader(
        train_dataset,
        sampler=torch.utils.data.RandomSampler(train_dataset, replacement=True, num_samples=int(1e10)),
        shuffle=False,
        pin_memory=True,
        batch_size=batch_size,
        num_workers=1,
    )
    train_iterations = iter(train_loader)

    model = Character_GPT(train_dataset.block_size, n_embd=layer_size, n_layer=n_layer, vocab_size=train_dataset.vocab_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.00004)

    for i in range(num_iterations):
        train_single_iteration(model, train_iterations)

        if i % checkpoint == 0:
            with torch.no_grad():
                print("Iteration: " + str(i) + "\n")
                print("Prompt: " + context)
                print("Generated result: ")
                x = torch.tensor([train_dataset.char2index[s] for s in context])[None, ...]
                y = model.generate(x, 500)[0]
                completion = ''.join([train_dataset.index2char[int(i)] for i in y])
                print(completion + "\n")
```

**Giải thích từng chi tiết kỹ thuật quan trọng trong `chargpt.py`:**
1. **`RandomSampler(..., replacement=True, num_samples=int(1e10))` (dòng 84):** Thay vì duyệt hết từng epoch bằng `shuffle=True`, `chargpt.py` bốc ngẫu nhiên có hoàn lại các cửa sổ 10 ký tự từ `input.txt` trong suốt `10.000` bước (`num_iterations`) liên tục. Khối `try / except StopIteration` ở dòng 48–52 đóng vai trò lưới an toàn nếu iterator chạy hết.
2. **`pin_memory=True, num_workers=1` (dòng 86–88):** Nạp batch trên 1 tiến trình nền song song (trên Windows nếu bị chậm hoặc lỗi spawn tiến trình con khi tự chạy thử, có thể đổi thành `num_workers=0`).
3. **`model.zero_grad(set_to_none=True)` (dòng 60):** Thay vì điền số `0` vào toàn bộ mảng `.grad`, PyTorch đặt con trỏ `.grad = None` — giảm một lượt ghi RAM ở mỗi bước cập nhật.
4. **Chi tiết cần chú ý trong file gốc CS188 (dòng 68 vs dòng 95):** Dòng 68 khai báo biến `learning_rate = 0.0004`, nhưng dòng 95 lại truyền cứng hằng số `lr=0.00004` (nhỏ hơn 10 lần nên các checkpoint đầu tiên văn bản sinh ra học khá chậm).
5. **Cách tạo đầu vào prompt ở dòng 108–110:**
   - `[train_dataset.char2index[s] for s in context]` đổi `"Pacman"` thành list 6 số nguyên (shape `(6,)`).
   - `[None, ...]` tương đương `.unsqueeze(0)`, thêm chiều batch `B = 1` ở đầu thành shape `(1, 6)` vì `Character_GPT.forward` yêu cầu 2D `(B, T)`. *(Lưu ý: mọi ký tự trong `context` như `'P'`, `'a'`, ... phải có mặt trong `input.txt`, nếu không sẽ báo `KeyError`.)*
   - `model.generate(x, 500)[0]` sinh thêm `500` ký tự nối tiếp vào `"Pacman"` rồi `[0]` lấy chuỗi duy nhất trong batch (dài 506 ký tự), cuối cùng `index2char` giải mã về chuỗi văn bản hoàn chỉnh để in ra màn hình sau mỗi `100` bước.
6. **Vì sao trong repo hiện tại chưa chạy ngay được `python chargpt.py`?** Đề CS188 yêu cầu tự tải tệp văn bản kịch Shakespeare (`input.txt`) bỏ vào thư mục `machinelearning/`. Do không có sẵn `input.txt`, Phần Mở Rộng **Thí nghiệm H2** ở Chương 3 đã xây dựng `CharAttentionLM` hoàn chỉnh hơn (có thêm `pos_emb` và đánh giá định lượng `val_loss`, `val_perplexity`, `val_acc`) trên chính mã nguồn Python của dự án!

---

## 2.8. Bảng Tổng hợp Các Lỗi Kinh Điển Hay Gặp Khi Làm Project 5

| Hiện tượng / Lỗi | Nguyên nhân gốc rễ | Cách sửa chuẩn |
| :--- | :--- | :--- |
| `RuntimeError: a leaf Variable that requires grad is being used in an in-place operation` ở Q1 | Sửa trực tiếp `model.w += y * x` ngoài vùng `no_grad()` | Bọc vòng huấn luyện Q1 trong `with no_grad():` |
| Q2 MSE bị kẹt ở mức cao (`> 0.3`), đường dự đoán bị cắt phẳng ở $y = 0$ | Đặt `relu` lên đầu ra lớp cuối `self.layer3` | Bỏ `relu` ở lớp cuối để mạng xuất được cả giá trị âm |
| Q3/Q4 học rất chậm hoặc accuracy không vượt nổi ~60–70% | (1) Gọi `softmax` trước `cross_entropy`, hoặc (2) quên `optimizer.zero_grad()` làm gradient cộng dồn qua mọi batch | Luôn trả **raw logits** cho `cross_entropy`, và gọi `optimizer.zero_grad()` ở đầu mỗi batch |
| Q4 báo lỗi không khớp chiều ma trận khi nhân `self.x_layer` | Truyền thẳng `batch['x']` dạng `(B, L, 47)` vào `model(x)` | Hoán vị trục bằng `x = movedim(batch['x'], 1, 0)` sang `(L, B, 47)` |
| Q5 lỗi Autograd hoặc bị trừ điểm vì import sai | Dùng `+=` in-place trên tensor cần grad, hoặc import `F.conv2d` trong `models.py` | Dùng `Output_Tensor = Output_Tensor + ...` và chỉ dùng đúng các hàm đã import sẵn |

---

# CHƯƠNG 3: PHẦN MỞ RỘNG TRONG `experiments/exp_ml.py`

Phần mở rộng nằm hoàn toàn trong [`experiments/exp_ml.py`](experiments/exp_ml.py) (699 dòng), được thiết kế nhằm **kiểm chứng định lượng** hiệu năng, giới hạn bộ nhớ và khả năng ứng dụng thực tế của chính các thành phần cốt lõi trong Project 5 (`models.Convolve`, `models.Attention`, MLP/CNN):

### Phương pháp đo lường chuẩn hóa (Micro-benchmark Hygiene)
Ở dòng 38 của `exp_ml.py`:
```python
# Co dinh 1 luong CPU de tranh nhieu tranh chap OpenMP khi do thoi gian micro-benchmark
torch.set_num_threads(1)
```
- **Tại sao phải cố định 1 luồng + warm-up + median?**
  1. Trên CPU đa nhân, OpenMP tự động chia luồng cho các tensor nhỏ gây ra chi phí đồng bộ hóa thất thường (nhiễu gấp nhiều lần). Cố định `1` luồng giúp so sánh hoàn toàn công bằng giữa các thuật toán.
  2. **3 lần warm-up** loại bỏ chi phí khởi tạo bộ nhớ đệm (cache / allocator) ở các lần gọi đầu tiên.
  3. **Trung vị (median) của 15 lần đo** (kèm độ lệch chuẩn `std`) chống nhiễu ngoại lai từ hệ điều hành tốt hơn trung bình cộng.

---

## 3.1. Thí nghiệm G — Quy mô Tích chập 2D (`Naive` vs `models.Convolve` vs `F.conv2d`)

### Code thiết kế thí nghiệm — [`experiments/exp_ml.py`](experiments/exp_ml.py) (dòng 53–134)
```python
def naive_convolve(inp: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    out_h = inp.shape[0] - weight.shape[0] + 1
    out_w = inp.shape[1] - weight.shape[1] + 1
    out = torch.zeros((out_h, out_w))
    kh, kw = weight.shape
    for i in range(out_h):
        for j in range(out_w):
            out[i, j] = torch.tensordot(inp[i:i + kh, j:j + kw], weight, dims=2)
    return out


def f_conv2d_wrapper(inp: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return F.conv2d(inp.unsqueeze(0).unsqueeze(0), weight.unsqueeze(0).unsqueeze(0)).squeeze(0).squeeze(0)
```
- **Ba mốc đối chiếu:**
  1. `naive_convolve`: 2 vòng lặp Python duyệt từng tọa độ ảnh đầu ra `(i, j)` và gọi `torch.tensordot(..., dims=2)` trên từng cửa sổ $k_h \times k_w$. Độ phức tạp số vòng lặp Python là $\mathcal{O}(H_{\text{out}} \cdot W_{\text{out}})$.
  2. `models.Convolve` (Q5): Đảo vòng lặp theo kích thước kernel $\mathcal{O}(k_h \cdot k_w)$, vector hóa toàn bộ không gian ảnh.
  3. `f_conv2d_wrapper`: Bọc hàm C++ `F.conv2d` chuẩn công nghiệp của PyTorch bằng cách thêm 2 chiều `(batch=1, channel=1)` qua `.unsqueeze(0).unsqueeze(0)` rồi bỏ đi sau khi tính.
- Trong `experiment_g()`: quét qua `sizes = [28, 64, 128, 256]` và `kernels = [3, 5, 7]`; chạy warm-up 3 lần rồi đo median 15 lần cho `models.Convolve` và `F.conv2d` (3 lần cho `Naive` với $H \le 128$, 1 lần cho $H = 256$ vì chạy rất lâu), đồng thời đo sai số tuyệt đối lớn nhất `max_err = max(|out_vec - out_naive|)`.

### Kết quả thực nghiệm — [`experiments/results/ml_convolve_scaling.csv`](experiments/results/ml_convolve_scaling.csv)

| Ảnh | Kernel | Naive (ms) | `models.Convolve` (ms) | `F.conv2d` (ms) | Speedup (`Naive / Vec`) | Tỷ lệ `Vec / F.conv2d` | Sai số tối đa (`Max Abs Err`) |
| :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `28x28` | `3x3` | 36.293 | 0.2400 ± 0.0049 | 0.0327 | **151.2×** | 7.34× | 4.8e-07 |
| `28x28` | `5x5` | 31.231 | 0.6255 ± 0.1047 | 0.1259 | **49.9×** | 4.97× | 1.91e-06 |
| `28x28` | `7x7` | 27.025 | 1.2412 ± 0.0952 | 0.1482 | **21.8×** | 8.38× | 3.81e-06 |
| `64x64` | `3x3` | 208.008 | 0.2841 ± 0.0042 | 0.0444 | **732.2×** | 6.40× | 9.5e-07 |
| `64x64` | `5x5` | 187.460 | 0.7090 ± 0.1365 | 0.1699 | **264.4×** | 4.17× | 2.38e-06 |
| `64x64` | `7x7` | 175.528 | 1.3490 ± 0.0364 | 0.2024 | **130.1×** | 6.67× | 4.77e-06 |
| `128x128` | `3x3` | 930.960 | 0.3505 ± 0.0265 | 0.0782 | **2,656.1×** | 4.48× | 7.2e-07 |
| `128x128` | `5x5` | 876.130 | 0.8891 ± 0.0294 | 0.3204 | **985.4×** | 2.77× | 2.38e-06 |
| `128x128` | `7x7` | 775.378 | 1.7808 ± 0.0513 | 0.4890 | **435.4×** | 3.64× | 9.54e-06 |
| `256x256` | `3x3` | 3,601.531 | 0.5898 ± 0.0250 | 0.4213 | **6,106.4×** | **1.40×** | 7.2e-07 |
| `256x256` | `5x5` | 3,897.420 | 1.6733 ± 0.1793 | 1.3101 | **2,329.2×** | **1.28×** | 2.86e-06 |
| `256x256` | `7x7` | 3,283.187 | 2.9247 ± 0.0472 | 1.5059 | **1,122.6×** | **1.94×** | 5.72e-06 |

**Phân tích chuyên sâu:**
- Ở `256x256` (`3x3`), `models.Convolve` tăng tốc tới **`6.106,4×`** so với `Naive` (`0.5898 ms` vs `3.601,531 ms`).
- Tỷ lệ `Vec / F.conv2d` giảm mạnh khi ảnh lớn dần: từ `7.34×` (ở `28x28`) xuống chỉ còn **`1.40×`** (`3x3`) và **`1.28×`** (`5x5`) ở `256x256`. Nguyên nhân: trên ảnh nhỏ, chi phí gọi hàm Python trong $k^2$ vòng lặp chiếm tỷ trọng lớn; trên ảnh lớn, thời gian tính toán SIMD trên hàng chục nghìn phần tử áp đảo hoàn toàn overhead Python.
- Sai số số học nằm ở mức $4.8 \times 10^{-7}$ đến $9.54 \times 10^{-6}$ (do thứ tự cộng số thực float32 khác nhau).

---

## 3.2. Thí nghiệm H — Quy mô Thời gian & Bộ nhớ Thực tế của Causal Self-Attention

### Code thiết kế thí nghiệm — [`experiments/exp_ml.py`](experiments/exp_ml.py) (dòng 140–212)
```python
def measure_attention_memory_kb(attn_module, x):
    B, T, C = x.shape
    tracemalloc.start()
    tracemalloc.reset_peak()
    q = attn_module.q_layer(x)
    k = attn_module.k_layer(x)
    v = attn_module.v_layer(x)
    M_raw = torch.matmul(q, torch.movedim(k, 1, 2)) / (C ** 0.5)
    M_masked = M_raw.masked_fill(attn_module.mask[:, :, :T, :T] == 0, float("-inf"))[0]
    W_attn = torch.softmax(M_masked, dim=-1)
    out = torch.matmul(W_attn, v)
    _, peak_py = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # Tong dung luong cac tensor trung gian phai luu cho backward (Q, K, V, M_raw, M_masked, W_attn, out)
    tensors_bytes = sum(t.numel() * t.element_size() for t in (q, k, v, M_raw, M_masked, W_attn, out))
    attn_score_plus_prob_bytes = (M_raw.numel() + W_attn.numel()) * 4
    return round(tensors_bytes / 1024.0, 1), round(attn_score_plus_prob_bytes / 1024.0, 1), round(peak_py / 1024.0, 1)
```
- **Điểm đắt giá của đoạn code trên:** Thay vì chỉ dùng công thức sách giáo khoa $B \cdot T^2 \cdot 4\text{ byte}$ cho một ma trận vuông duy nhất (`theo_attn_kb`), `measure_attention_memory_kb` tính chính xác **tổng dung lượng 7 tensor kích hoạt trung gian** mà đồ thị Autograd buộc phải giữ lại trong pha Forward để phục vụ pha Backward:
  - 4 tensor kích thước `(B, T, C)`: `q, k, v, out` $\implies 4 \cdot B \cdot T \cdot C \cdot 4$ byte.
  - 3 tensor kích thước `(B, T, T)`: `M_raw, M_masked, W_attn` $\implies 3 \cdot B \cdot T^2 \cdot 4$ byte.
- Trong `experiment_h()`: với `batch_size = 8`, quét $T \in \{16, 64, 128, 256, 512\}$ và $C \in \{64, 128, 256\}$; chạy đầy đủ cả **Forward + Backward** (`y = attn(x); y.sum().backward()`), warm-up 3 lần rồi lấy median của 15 lần đo.

### Kết quả thực nghiệm — [`experiments/results/ml_attention_scaling.csv`](experiments/results/ml_attention_scaling.csv)

| `T` | `MatrixKB` ($B\cdot T^2\cdot 4\text{B}$) | `AttnTensorsKB` | `TotalActKB` (`C=64 / 128 / 256`) | `FW+BW Time (ms)` (`C=64 / 128 / 256`) | Throughput `Tok/s` (`C=64 / 128 / 256`) |
| :---: | ---: | ---: | :--- | :--- | :--- |
| **16** | 8.0 | 16.0 | 152.0 / 280.0 / 536.0 | 1.102±0.032 / 1.634±0.074 / 3.319±0.099 | 116,121 / 78,316 / 38,570 |
| **64** | 128.0 | 256.0 | 896.0 / 1,408.0 / 2,432.0 | 2.355±0.068 / 4.435±0.272 / 11.810±0.307 | **217,428** / 115,435 / 43,352 |
| **128** | 512.0 | 1,024.0 | 2,560.0 / 3,584.0 / 5,632.0 | 5.214±0.138 / 10.346±0.364 / 35.250±9.078 | 196,402 / 98,975 / 29,049 |
| **256** | 2,048.0 | 4,096.0 | 8,192.0 / 10,240.0 / 14,336.0 | 20.042±2.283 / 32.556±2.322 / 68.171±3.633 | 102,187 / 62,907 / 30,042 |
| **512** | 8,192.0 | 16,384.0 | **28,672.0 / 32,768.0 / 40,960.0** | 58.197±3.113 / 98.775±15.150 / 255.012±26.965 | 70,381 / 41,468 / 16,062 |

**Phân tích định lượng (`experiments/summarize.py`):**
- Tại `C = 64`, hồi quy log-log cho thấy:
  - Thời gian `FW+BW` ($T \ge 64$) tăng theo $\sim T^{1.58}$ ($R^2 = 0.991$).
  - Tổng bộ nhớ kích hoạt `TotalActKB` tăng theo $\sim T^{1.51}$ ($R^2 = 0.994$).
  - *Giải thích toán học:* Độ phức tạp tổng của Attention là $\mathcal{O}(T \cdot C^2 + T^2 \cdot C)$. Khi $T$ nhỏ, số hạng tuyến tính $T C^2$ (3 lớp chiếu $Q, K, V$) chiếm ưu thế; khi $T$ tăng lên $256 \dots 512$, số hạng bậc hai $T^2 C$ bắt đầu thống trị, khiến số mũ hiệu dụng chuyển dần từ $1 \to 2$.
- **Đỉnh và suy giảm thông lượng (`Tok/s`):** Ở `C=64`, throughput đạt đỉnh **`217.428 tok/s`** tại `T=64` (khấu hao tốt overhead gọi hàm), sau đó lao dốc xuống **`70.381 tok/s`** tại `T=512` (giảm hơn $3\times$) do chi phí bậc hai $\mathcal{O}(T^2)$.
- **Chênh lệch bộ nhớ thực tế:** Tại `T=512, C=64`, `TotalActKB = 28.672 KB` gấp **$3.5\times$** con số lý thuyết 1 ma trận `8.192 KB` — minh chứng trực tiếp cho lý do các LLM hiện đại phải sử dụng **FlashAttention** (tính theo khối SRAM mà không vật chất hóa ma trận $T \times T$ ra HBM).

![Phân tích quy mô thời gian và bộ nhớ của Q5 Convolve và Q6 Attention](experiments/figures/p5_scaling_performance.png)

---

## 3.3. Thí nghiệm H2 — Mô Hình Ngôn Ngữ Ký Tự `CharAttentionLM` Dùng `models.Attention`

### Code thiết kế mô hình — [`experiments/exp_ml.py`](experiments/exp_ml.py) (dòng 218–253)
```python
class CharAttentionLM(nn.Module):
    def __init__(self, vocab_size, emb_dim=48, block_size=32):
        super().__init__()
        self.block_size = block_size
        self.tok_emb = nn.Embedding(vocab_size, emb_dim)
        self.pos_emb = nn.Embedding(block_size, emb_dim)
        self.attn1 = models.Attention(layer_size=emb_dim, block_size=block_size)
        self.ln1 = nn.LayerNorm(emb_dim)
        self.ffn = nn.Sequential(nn.Linear(emb_dim, emb_dim * 2), nn.ReLU(), nn.Linear(emb_dim * 2, emb_dim))
        self.ln2 = nn.LayerNorm(emb_dim)
        self.head = nn.Linear(emb_dim, vocab_size)

    def forward(self, idx):
        B, T = idx.shape
        pos = torch.arange(T).unsqueeze(0)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        attn_outs = [self.attn1(x[b:b + 1]) for b in range(B)]
        a_out = torch.cat(attn_outs, dim=0)
        x = self.ln1(x + a_out)
        x = self.ln2(x + self.ffn(x))
        return self.head(x)


class CharBigramMLP(nn.Module):
    def __init__(self, vocab_size, emb_dim=48):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim)
        self.net = nn.Sequential(nn.Linear(emb_dim, emb_dim * 2), nn.ReLU(), nn.Linear(emb_dim * 2, vocab_size))

    def forward(self, idx):
        return self.net(self.emb(idx))
```
- **Giải thích kiến trúc `CharAttentionLM`:**
  - **Dòng 223–224 & 236 (`tok_emb + pos_emb`):** Khác với RNN tự biết thứ tự do xử lý tuần tự, Self-Attention bản chất bất biến hoán vị, nên **bắt buộc phải cộng thêm Positional Embedding (`pos_emb`)** để token biết mình đứng ở vị trí thứ mấy trong đoạn 32 ký tự!
  - **Dòng 225–229:** Xây một khối Transformer hoàn chỉnh gồm: `models.Attention` (từ Q6) → `Residual + LayerNorm` (`ln1`) → `Feed-Forward Network` mở rộng $2\times$ (`48 → 96 → 48`) → `Residual + LayerNorm` (`ln2`) → `head` chiếu về `vocab_size = 92` logits.
  - **Dòng 238–239:** Cẩn trọng gọi `self.attn1(x[b:b + 1])` từng mẫu một rồi `torch.cat(..., dim=0)` để cô lập hoàn toàn từng mẫu trong batch.
  - **Baseline `CharBigramMLP`:** Không có Attention, chỉ ánh xạ độc lập từng ký tự hiện tại $x_t$ sang dự đoán $x_{t+1}$.
- **Thiết lập huấn luyện (`experiment_char_lm`, dòng 256–334):** Nối mã nguồn 3 tệp `scenario.py`, `models.py`, `multiAgents.py` (`vocab_size = 92`), chia **85% train / 15% validation**, `block_size = 32`, `batch_size = 16`, 30 train batches / 10 val batches, `Adam(lr = 0.005)`, huấn luyện 12 epochs, đo `val_perplexity = exp(val_loss)` (số ký tự trung bình mà mô hình còn phân vân ở mỗi bước — càng thấp càng tốt).

### Kết quả thực nghiệm — [`experiments/results/ml_char_lm.csv`](experiments/results/ml_char_lm.csv)

| Mô hình | Epoch | Train Loss | Val Loss | Val Perplexity | Val Accuracy |
| :--- | :---: | ---: | ---: | ---: | ---: |
| `Attention-CharLM (Q6)` | 1 | 3.2988 | 2.7331 | 15.38 | 35.02% |
| `Attention-CharLM (Q6)` | 4 | 2.4381 | 2.2670 | 9.65 | 40.82% |
| `Attention-CharLM (Q6)` | 8 | 2.1618 | 2.1980 | 9.01 | 43.13% |
| `Attention-CharLM (Q6)` | **12** | **1.9496** | **2.1852** | **8.89** | **44.73%** |
| `Bigram-MLP (No Attention)` | 1 | 3.2153 | 2.5514 | 12.82 | 37.40% |
| `Bigram-MLP (No Attention)` | 4 | 2.4906 | 2.3024 | 10.00 | 39.57% |
| `Bigram-MLP (No Attention)` | 8 | 2.4348 | 2.2756 | 9.73 | 40.27% |
| `Bigram-MLP (No Attention)` | **12** | **2.4176** | **2.2740** | **9.72** | **40.57%** |

- **Kết luận:** `Bigram-MLP` chỉ nhớ cặp ký tự kề nhau nên bão hòa sớm quanh `40.57%` (`PPL = 9.72`). Nhờ `models.Attention` kết hợp thông tin trong cửa sổ 32 ký tự, `Attention-CharLM` nắm bắt được cú pháp Python (`def`, `self.`, thụt lề), giảm Perplexity xuống **`8.89`** và tăng độ chính xác lên **`44.73%`** (`+4.16%`).

---

## 3.4. Thí nghiệm I — Kết nối Project 2 ↔ Project 5: Học Bắt Chước trên `MegaCity 31x21`

Thí nghiệm I kiểm chứng một câu hỏi kinh điển của AI hiện đại: *Liệu có thể "chưng cất" (distill) một tác tử tìm kiếm cây chậm chạp (Project 2: `AlphaBeta-d2`) vào một mạng nơ-ron cực nhanh (Project 5: MLP/CNN) bằng **Behavioral Cloning (Học bắt chước)** hay không?*

### Code thiết kế đặc trưng & 2 Mạng Học sinh — [`experiments/exp_ml.py`](experiments/exp_ml.py) (dòng 344–460)

**1. Trích xuất đầu vào từ trạng thái game (`extract_state_tensors`, dòng 344–419):**
- **Hai cửa sổ không gian $7 \times 7$ lấy Pacman làm tâm** (`dr, dc in range(-3, 4)`):
  - `attract_patch` `(7, 7)`: đánh dấu thức ăn `+1.0`, capsule hoặc ma đang sợ `+2.0`.
  - `danger_patch` `(7, 7)`: đánh dấu tường/ngoài biên `-0.5`, ma đang hoạt động `-2.0`.
- **Vector 16 đặc trưng định hướng** (4 hướng `North, South, East, West` × 4 chỉ số cho mỗi hướng — lưu ý docstring cũ ghi "14" nhưng code thực tế tạo đúng **16** phần tử `[is_leg, f_feat, c_feat, g_feat]`):
  - `is_leg`: hướng đó có hợp lệ không (`1.0` / `0.0`).
  - `f_feat`: $\frac{1}{d_{\text{food}} + 1}$ (nghịch đảo khoảng cách mê cung tới thức ăn gần nhất nếu đi hướng đó).
  - `c_feat`: $\frac{1}{d_{\text{capsule/scared}} + 1}$.
  - `g_feat`: `-1.0` nếu khoảng cách tới ma hoạt động $\le 1$, ngược lại $-\frac{1}{d_{\text{ghost}} + 1}$.

**2. Hai mô hình Học sinh (`ImitationMLP` & `ImitationCNN`, dòng 422–459):**
```python
class ImitationMLP(nn.Module):
    def __init__(self, in_dim=16 + 98, hidden=128, num_actions=5):
        super().__init__()
        self.l1 = nn.Linear(in_dim, hidden)
        self.l2 = nn.Linear(hidden, 64)
        self.l3 = nn.Linear(64, num_actions)

    def forward(self, patch_a, patch_d, vec):
        flat = torch.cat([patch_a.flatten(start_dim=1), patch_d.flatten(start_dim=1), vec], dim=1)
        x = F.relu(self.l1(flat))
        x = F.relu(self.l2(x))
        return self.l3(x)


class ImitationCNN(nn.Module):
    def __init__(self, vec_dim=16, hidden=128, num_actions=5):
        super().__init__()
        self.w_attract = nn.Parameter(torch.randn(3, 3) * 0.35)
        self.w_danger = nn.Parameter(torch.randn(3, 3) * 0.35)
        # 7x7 convolve 3x3 -> 5x5 = 25 moi kenh -> 50 + vec_dim
        self.ln = nn.LayerNorm(50 + vec_dim)
        self.fc1 = nn.Linear(50 + vec_dim, hidden)
        self.fc2 = nn.Linear(hidden, 64)
        self.fc3 = nn.Linear(64, num_actions)

    def forward_single(self, patch_a_2d, patch_d_2d, vec_1d):
        ca = F.relu(models.Convolve(patch_a_2d, self.w_attract)).flatten()
        cd = F.relu(models.Convolve(patch_d_2d, self.w_danger)).flatten()
        feat = self.ln(torch.cat([ca, cd, vec_1d], dim=0))
        return self.fc3(F.relu(self.fc2(F.relu(self.fc1(feat)))))

    def forward(self, patch_a, patch_d, vec):
        return torch.stack([
            self.forward_single(patch_a[i], patch_d[i], vec[i])
            for i in range(len(vec))
        ])
```
- **`ImitationMLP`:** Duỗi thẳng hai bản đồ $7\times 7$ ($49 + 49 = 98$) ghép với `16` đặc trưng hướng thành vector `114` chiều, đưa qua MLP `114 → 128 → 64 → 5` hành động (`North, South, East, West, Stop`).
- **`ImitationCNN`:** Học 2 bộ lọc $3\times 3$ riêng biệt (`w_attract`, `w_danger`) gọi trực tiếp hàm **`models.Convolve`** (Q5) trên bản đồ $7\times 7$ ra $5\times 5 = 25$ mỗi kênh (tổng $50$), ghép với `16` đặc trưng hướng qua `LayerNorm(66)` rồi qua `66 → 128 → 64 → 5`.

**3. Quy trình thu thập dữ liệu, huấn luyện & thi đấu vòng kín (dòng 484–638):**
- **Thu thập dữ liệu (`DataCollector`):** Giáo viên `AlphaBetaAgent("mazeBetterEvaluationFunction", "2")` chơi 6 ván (`ep_seed = 1..6`, xen kẽ `DirectionalGhost` và `RandomGhost`, giới hạn 200 nước/ván) trên `MegaCity 31x21` → thu được **`1.139` mẫu**.
- **Huấn luyện:** Chia **80% train / 20% val**, huấn luyện 25 epochs với `Adam(lr = 0.008)`, `batch_size = 32`, `F.cross_entropy`.
- **Suy luận thực chiến (`NeuralPacmanAgent`, dòng 560–594):**
  ```python
  def action_priority(a):
      dx, dy = game.Actions.directionToVector(a)
      nx, ny = int(px + dx), int(py + dy)
      pen = 0.45 * self.visits[(nx, ny)] + (0.6 if a == "Stop" else 0.0)
      return float(logits[ACTION_TO_IDX[a]].item()) - pen
  ```
  Tác tử chỉ chọn trong tập nước đi hợp lệ `legal`, đồng thời trừ nhẹ điểm phạt `0.45 * visits` nếu bước lại ô vừa ghé (tự xóa bộ đếm `visits` mỗi khi ăn được thức ăn mới) và phạt `0.6` nếu đứng yên `Stop` để hạn chế kẹt vòng lặp. Đánh giá trên **8 seeds (`s = 1..8`)** đối đầu **3 `DirectionalGhost`**, giới hạn tối đa 300 nước/ván.

### Kết quả thực nghiệm — [`experiments/results/ml_imitation.csv`](experiments/results/ml_imitation.csv)

| Tác tử | Val Accuracy | Điểm trung bình ± Std | Tỷ lệ ăn thức ăn | Số nước sống | Thời gian / nước | Tăng tốc suy luận |
| :--- | :---: | ---: | :---: | ---: | ---: | ---: |
| `Teacher: AlphaBeta-d2 (mazeEval)` | 100.0% | **+939.2 ± 440.7** | **66.13%** | 247.0 | 15.545 ms | 1.0× |
| `Imitation-MLP (Project 5 Q3)` | **86.40%** | -221.9 ± 195.7 | **27.56%** | 94.4 | **0.751 ms** | **20.7×** |
| `Imitation-CNN (models.Convolve Q5)` | 85.53% | -344.1 ± 169.6 | 14.85% | 42.9 | 1.317 ms | **11.8×** |

### Bài học Khoa học: Tại sao 86.4% Offline Accuracy vẫn thua xa Teacher khi Chơi Thật?
1. **Lợi ích tốc độ vượt trội:** Mạng nơ-ron chỉ cần 1 lượt forward pass (`0.751 ms/move`), **nhanh hơn Alpha-Beta tới `20.7×`** (`15.545 ms/move`).
2. **Hiện tượng *Covariate Shift* (Lệch phân phối trong điều khiển vòng kín):**
   - Khi dự đoán tĩnh (*i.i.d. validation*), sai số mỗi bước chỉ khoảng $\epsilon \approx 13.6\%$.
   - Nhưng khi tự cầm lái liên tục $T$ bước (*closed-loop*), chỉ cần 1 bước đi lệch là Pacman lạc vào trạng thái góc tường hoặc bị ma áp sát mà trong 1.139 mẫu quỹ đạo đẹp của Teacher **chưa bao giờ xuất hiện**. Mạng nơ-ron không biết cách xử lý trạng thái ngoài phân phối (*out-of-distribution*), dẫn tới sai lầm nối tiếp sai lầm với tổng lỗi tích lũy bậc hai $\mathcal{O}(\epsilon T^2)$.
3. **Cầu nối tất yếu sang Học Tăng Cường (Project 3) & DAgger:**
   - Học có giám sát thuần túy (Project 5) không tự sửa được lỗi trên quỹ đạo do chính mình tạo ra.
   - Để vượt qua *Covariate Shift*, hoặc ta để tác tử tự trải nghiệm sai lầm và nhận thưởng/phạt trực tiếp như **Q-Learning (Project 3)**, hoặc dùng **DAgger (Dataset Aggregation)** — cho học sinh tự chơi rồi nhờ Teacher gán nhãn lại chính những tình huống hiểm nghèo mà học sinh tự đi vào.

![Học bắt chước trên MegaCity 31x21 và Character LM dùng Q6 Attention](experiments/figures/p5_megacity_imitation_charlm.png)

---

## Tóm tắt Lệnh Chạy Kiểm tra & Tái lập Toàn bộ Kết quả

```powershell
# 1. Chấm điểm tự động toàn bộ Project 5 (Q1 - Q6, tổng 25/25 điểm)
cd d:\AIT2004_7\machinelearning
python autograder.py

# Chấm riêng từng câu (q1 .. q6), có thể thêm --no-graphics để chạy nhanh không mở cửa sổ
python autograder.py -q q5
python autograder.py --no-graphics

# 2. Chạy toàn bộ Phần mở rộng ML (Thí nghiệm G, H, H2, I) từ thư mục gốc
cd d:\AIT2004_7
python experiments/exp_ml.py

# Hoặc chỉ chạy riêng Thí nghiệm I (Imitation Learning trên Mega-City)
python experiments/exp_ml.py --only-imitation
```

Các tệp kết quả CSV tương ứng:
- [`experiments/results/ml_convolve_scaling.csv`](experiments/results/ml_convolve_scaling.csv)
- [`experiments/results/ml_attention_scaling.csv`](experiments/results/ml_attention_scaling.csv)
- [`experiments/results/ml_char_lm.csv`](experiments/results/ml_char_lm.csv)
- [`experiments/results/ml_imitation.csv`](experiments/results/ml_imitation.csv)
