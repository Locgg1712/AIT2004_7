"""
exp_noise.py — Phần mở rộng Project 5: Nhận dạng chữ số viết tay trong môi trường nhiễu.

Đánh giá độ bền (robustness) của mô hình Q3 (DigitClassificationModel) và thực nghiệm đối chứng
(Ablation Study) giữa 3 cấu hình trên 5.000 ảnh kiểm thử MNIST:
  1. Q3-Clean              : Mô hình Q3 huấn luyện chuẩn trên dữ liệu sạch (q3_digit_mlp.pt).
  2. Q3-Clean + Median3x3  : Áp dụng bộ lọc trung vị 3x3 khử nhiễu trước khi đưa vào Q3-Clean.
  3. Q3-NoiseAug           : Cùng kiến trúc Q3 nhưng huấn luyện tăng cường nhiễu (Noise Data Augmentation).

Ba loại nhiễu khảo sát:
  - Nhiễu Gaussian (sigma = 0.0, 0.1, 0.2, 0.3, 0.4, 0.5)
  - Nhiễu Muối tiêu / Salt & Pepper (p = 0.0, 0.05, 0.10, 0.20, 0.30)
  - Che khuất cục bộ / Random Occlusion (ô vuông k x k, k = 0, 4, 8, 12)

Đầu ra:
  - experiments/results/noise_robustness.csv
  - experiments/checkpoints/q3_digit_mlp_noisy.pt
  - experiments/figures/p5_noise_samples.png
  - experiments/figures/p5_noise_robustness.png
"""
import csv
import os
import shutil
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from PIL import Image, ImageFilter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PROJ_ML = os.path.join(ROOT, "machinelearning")
CKPT_DIR = os.path.join(HERE, "checkpoints")
RES_DIR = os.path.join(HERE, "results")
FIG_DIR = os.path.join(HERE, "figures")
LATEX_FIG_DIR = os.path.join(ROOT, "latex", "figures")

Q3_CLEAN_CKPT = os.path.join(CKPT_DIR, "q3_digit_mlp.pt")
Q3_NOISY_CKPT = os.path.join(CKPT_DIR, "q3_digit_mlp_noisy.pt")

sys.path.insert(0, PROJ_ML)
import backend  # noqa: E402
import losses   # noqa: E402
import models   # noqa: E402
import train    # noqa: E402

backend.use_graphics = False


def add_gaussian_noise(imgs: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    if sigma <= 0.0:
        return imgs.copy()
    noise = rng.normal(0.0, sigma, size=imgs.shape).astype(np.float32)
    return np.clip(imgs + noise, 0.0, 1.0)


def add_salt_pepper_noise(imgs: np.ndarray, prob: float, rng: np.random.Generator) -> np.ndarray:
    if prob <= 0.0:
        return imgs.copy()
    out = imgs.copy()
    u = rng.random(imgs.shape)
    out[u < prob / 2.0] = 0.0
    out[(u >= prob / 2.0) & (u < prob)] = 1.0
    return out


def add_occlusion(imgs: np.ndarray, patch_size: int, rng: np.random.Generator) -> np.ndarray:
    if patch_size <= 0:
        return imgs.copy()
    out = imgs.reshape(-1, 28, 28).copy()
    n = len(out)
    max_pos = 28 - patch_size
    ys = rng.integers(0, max_pos + 1, size=n)
    xs = rng.integers(0, max_pos + 1, size=n)
    for i in range(n):
        out[i, ys[i]:ys[i] + patch_size, xs[i]:xs[i] + patch_size] = 0.0
    return out.reshape(n, 784)


def apply_median_filter_batch(imgs: np.ndarray) -> np.ndarray:
    """Áp dụng bộ lọc trung vị 3x3 (PIL MedianFilter) cho từng ảnh 28x28."""
    n = len(imgs)
    out = np.empty_like(imgs, dtype=np.float32)
    for i in range(n):
        u8 = np.clip(imgs[i].reshape(28, 28) * 255.0, 0, 255).astype(np.uint8)
        filt = Image.fromarray(u8, mode="L").filter(ImageFilter.MedianFilter(size=3))
        out[i] = np.asarray(filt, dtype=np.float32).reshape(784) / 255.0
    return out


def evaluate_model(model: torch.nn.Module, imgs: np.ndarray, labels: np.ndarray) -> float:
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(imgs, dtype=torch.float32))
        preds = logits.argmax(dim=1).numpy()
    return float((preds == labels).mean())


def load_or_train_clean_q3(ds):
    os.makedirs(CKPT_DIR, exist_ok=True)
    model = models.DigitClassificationModel()
    if os.path.exists(Q3_CLEAN_CKPT):
        ckpt = torch.load(Q3_CLEAN_CKPT, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["state_dict"])
    else:
        torch.manual_seed(42)
        ds.model = model
        train.train_digitclassifier(model, ds)
        torch.save({"state_dict": model.state_dict()}, Q3_CLEAN_CKPT)
    model.eval()
    return model


def load_or_train_noisy_q3(ds, force: bool = False):
    """Huấn luyện Q3 cùng kiến trúc nhưng trộn nhiễu Gaussian + Muối tiêu + Che khuất (Noise Augmentation)."""
    os.makedirs(CKPT_DIR, exist_ok=True)
    model = models.DigitClassificationModel()
    if not force and os.path.exists(Q3_NOISY_CKPT):
        ckpt = torch.load(Q3_NOISY_CKPT, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        return model

    print("Đang huấn luyện Q3-NoiseAug (Data Augmentation với nhiễu Gaussian, Muối tiêu, Che khuất)...", flush=True)
    t0 = time.time()
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    dataloader = DataLoader(ds, batch_size=128, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    model.train()
    for epoch in range(1, 13):
        for batch in dataloader:
            x_np = batch["x"].numpy()
            y = batch["label"]
            mode = int(rng.integers(0, 4))
            if mode == 1:
                sigma = float(rng.uniform(0.10, 0.40))
                x_np = add_gaussian_noise(x_np, sigma, rng)
            elif mode == 2:
                prob = float(rng.uniform(0.05, 0.25))
                x_np = add_salt_pepper_noise(x_np, prob, rng)
            elif mode == 3:
                k = int(rng.choice([4, 8, 10]))
                x_np = add_occlusion(x_np, k, rng)
            x = torch.tensor(x_np, dtype=torch.float32)

            optimizer.zero_grad()
            loss = losses.digitclassifier_loss(model(x), y)
            loss.backward()
            optimizer.step()
        if epoch in (1, 4, 8, 12):
            val_acc = evaluate_model(model, ds.dev_images, ds.dev_labels)
            print(f"  [Q3-NoiseAug] epoch={epoch:2d} | clean_val_acc={val_acc*100:.2f}%", flush=True)

    torch.save({"state_dict": model.state_dict()}, Q3_NOISY_CKPT)
    print(f"  -> Đã lưu {Q3_NOISY_CKPT} ({time.time() - t0:.1f}s)", flush=True)
    model.eval()
    return model


def plot_noise_samples(test_images, test_labels):
    """Vẽ lưới ảnh minh họa 1 chữ số MNIST dưới các mức nhiễu và sau lọc Median 3x3."""
    rng = np.random.default_rng(7)
    idx = int(np.where(test_labels == 3)[0][0])
    base = test_images[idx:idx + 1]

    samples = [
        ("Ảnh gốc sạch\n(MNIST)", base[0]),
        ("Gaussian\nσ = 0.2", add_gaussian_noise(base, 0.2, rng)[0]),
        ("Gaussian\nσ = 0.4", add_gaussian_noise(base, 0.4, rng)[0]),
        ("Muối tiêu\np = 0.20", add_salt_pepper_noise(base, 0.20, rng)[0]),
        ("Muối tiêu p=0.20\n+ Median 3x3", apply_median_filter_batch(add_salt_pepper_noise(base, 0.20, np.random.default_rng(7)))[0]),
        ("Che khuất\n8x8", add_occlusion(base, 8, rng)[0]),
    ]

    fig, axes = plt.subplots(1, len(samples), figsize=(13.5, 2.7))
    fig.suptitle("Minh họa chữ số MNIST trong các môi trường nhiễu và sau bộ lọc trung vị 3x3", fontsize=11.5, fontweight="bold")
    for ax, (title, img) in zip(axes, samples):
        ax.imshow(img.reshape(28, 28), cmap="gray", vmin=0.0, vmax=1.0)
        ax.set_title(title, fontsize=9.5)
        ax.axis("off")
    plt.tight_layout()
    out_path = os.path.join(FIG_DIR, "p5_noise_samples.png")
    plt.savefig(out_path, dpi=180)
    plt.close()
    if os.path.isdir(LATEX_FIG_DIR):
        shutil.copy2(out_path, os.path.join(LATEX_FIG_DIR, "p5_noise_samples.png"))
    print(f"  -> Đã lưu {out_path}")


def plot_robustness_curves(rows):
    """Vẽ 3 đồ thị so sánh Accuracy của Q3-Clean, Q3-Clean+Median3x3 và Q3-NoiseAug."""
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6))
    configs = [
        ("gaussian", "Nhiễu Gaussian (độ lệch chuẩn σ)", "Độ lệch chuẩn σ"),
        ("salt_pepper", "Nhiễu Muối tiêu (tỉ lệ p)", "Tỉ lệ điểm ảnh nhiễu p"),
        ("occlusion", "Che khuất cục bộ (ô vuông k×k)", "Kích thước ô che khuất k (px)"),
    ]
    styles = [
        ("acc_clean", "Q3-Clean (Baseline)", "#dc2626", "o"),
        ("acc_median", "Q3-Clean + Median 3x3", "#2563eb", "s"),
        ("acc_noise_aug", "Q3-NoiseAug (Data Aug)", "#059669", "^"),
    ]

    for ax, (ntype, title, xlabel) in zip(axes, configs):
        sub = [r for r in rows if r["noise_type"] == ntype]
        xs = [r["level"] for r in sub]
        for key, label, color, marker in styles:
            ys = [r[key] * 100.0 for r in sub]
            ax.plot(xs, ys, marker=marker, color=color, linewidth=2.2, markersize=6, label=label)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=9.5)
        ax.set_ylabel("Độ chính xác tập kiểm thử (%)", fontsize=9.5)
        ax.set_ylim(20, 102)
        ax.grid(True, linestyle="--", alpha=0.45)
        ax.legend(fontsize=8.5, loc="lower left")

    fig.suptitle("Project 5 Mở rộng: So sánh độ bền nhận dạng chữ số trong 3 môi trường nhiễu (5.000 ảnh MNIST test)",
                 fontsize=11.5, fontweight="bold")
    plt.tight_layout()
    out_path = os.path.join(FIG_DIR, "p5_noise_robustness.png")
    plt.savefig(out_path, dpi=200)
    plt.close()
    if os.path.isdir(LATEX_FIG_DIR):
        shutil.copy2(out_path, os.path.join(LATEX_FIG_DIR, "p5_noise_robustness.png"))
    print(f"  -> Đã lưu {out_path}")


def main():
    os.makedirs(RES_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)

    dummy = models.DigitClassificationModel()
    ds = backend.DigitClassificationDataset(dummy)
    test_imgs = ds.test_images.astype(np.float32)
    test_lbls = ds.test_labels

    m_clean = load_or_train_clean_q3(ds)
    m_noisy = load_or_train_noisy_q3(ds, force=("--retrain" in sys.argv))

    rows = []
    specs = [
        ("gaussian", [0.0, 0.1, 0.2, 0.3, 0.4, 0.5], add_gaussian_noise),
        ("salt_pepper", [0.0, 0.05, 0.10, 0.20, 0.30], add_salt_pepper_noise),
        ("occlusion", [0, 4, 8, 12], add_occlusion),
    ]

    print("\n" + "=" * 86)
    print("ĐÁNH GIÁ NHẬN DẠNG CHỮ SỐ TRONG MÔI TRƯỜNG NHIỄU (5.000 ẢNH MNIST TEST)")
    print("=" * 86)
    for ntype, levels, fn in specs:
        for lv in levels:
            rng = np.random.default_rng(1234)
            noisy_imgs = fn(test_imgs, lv, rng)
            med_imgs = apply_median_filter_batch(noisy_imgs)

            acc_c = evaluate_model(m_clean, noisy_imgs, test_lbls)
            acc_m = evaluate_model(m_clean, med_imgs, test_lbls)
            acc_n = evaluate_model(m_noisy, noisy_imgs, test_lbls)

            rows.append({
                "noise_type": ntype,
                "level": lv,
                "acc_clean": round(acc_c, 4),
                "acc_median": round(acc_m, 4),
                "acc_noise_aug": round(acc_n, 4),
                "gain_median_pp": round((acc_m - acc_c) * 100.0, 2),
                "gain_noise_aug_pp": round((acc_n - acc_c) * 100.0, 2),
            })
            print(f"  [{ntype:11s}] level={str(lv):4s} | Clean={acc_c*100:5.2f}% | "
                  f"Median3x3={acc_m*100:5.2f}% ({(acc_m-acc_c)*100:+6.2f}pp) | "
                  f"NoiseAug={acc_n*100:5.2f}% ({(acc_n-acc_c)*100:+6.2f}pp)", flush=True)

    csv_path = os.path.join(RES_DIR, "noise_robustness.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n  -> Đã lưu {csv_path} ({len(rows)} dòng)")

    plot_noise_samples(test_imgs, test_lbls)
    plot_robustness_curves(rows)


if __name__ == "__main__":
    main()
