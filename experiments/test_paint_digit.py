"""
test_paint_digit.py — Công cụ huấn luyện/lưu trọng số Project 5 (Q3 MLP & Q5 CNN)
và kiểm thử ảnh chữ số viết tay vẽ từ MS Paint (hoặc bất kỳ ảnh ngoài nào).

Tự động căn chỉnh Domain chuẩn MNIST (LeCun et al.):
  1. Chuyển ảnh xám (Grayscale) & tự động phát hiện nền trắng/đen để đảo về chuẩn
     MNIST (nền ĐEN = 0.0, nét chữ TRẮNG = 1.0).
  2. Khử nhiễu nền nhẹ & cắt khung bao vừa khít chữ số (Bounding Box Crop).
  3. Làm dày nét nhẹ nếu nét vẽ quá mảnh trên canvas lớn, rồi thu nhỏ GIỮ TỶ LỆ
     vào hộp 20x20 (tránh bóp méo số gầy như số 1).
  4. Đặt vào khung 28x28 và dịch chuyển theo Trọng tâm Khối lượng (Center of Mass)
     về chính giữa (13.5, 13.5) — khớp 100% với phân phối tập huấn luyện mnist.npz.

Cách dùng:
  1) Chỉ huấn luyện & lưu checkpoint (chạy 1 lần duy nhất):
       python experiments/test_paint_digit.py --train-only
  2) Test 1 ảnh vẽ từ Paint (tự mở hình so sánh + in Top-5 xác suất):
       python experiments/test_paint_digit.py my_digit.png
  3) Test nhiều ảnh hoặc không truyền tham số (tự bật hộp thoại chọn file Windows):
       python experiments/test_paint_digit.py
"""
import argparse
import os
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PROJ_ML = os.path.join(ROOT, "machinelearning")
CKPT_DIR = os.path.join(HERE, "checkpoints")
Q3_CKPT = os.path.join(CKPT_DIR, "q3_digit_mlp.pt")
Q5_CKPT = os.path.join(CKPT_DIR, "q5_digit_cnn.pt")

sys.path.insert(0, PROJ_ML)
import backend  # noqa: E402
import models   # noqa: E402
import train    # noqa: E402

# Tắt cửa sổ vẽ quá trình train của backend.py để huấn luyện nhanh
backend.use_graphics = False


def train_and_save_models(force: bool = False):
    """Huấn luyện (nếu chưa có checkpoint) và lưu Q3 MLP + Q5 CNN."""
    os.makedirs(CKPT_DIR, exist_ok=True)

    # --- Q3: DigitClassificationModel (60,000 ảnh MNIST) ---
    if force or not os.path.exists(Q3_CKPT):
        print("[1/2] Đang huấn luyện Q3 DigitClassificationModel (60.000 ảnh MNIST)...", flush=True)
        t0 = time.time()
        torch.manual_seed(42)
        np.random.seed(42)
        q3_model = models.DigitClassificationModel()
        q3_ds = backend.DigitClassificationDataset(q3_model)
        train.train_digitclassifier(q3_model, q3_ds)
        val_acc = q3_ds.get_validation_accuracy()
        # Tính thêm accuracy trên tập test (5.000 ảnh)
        with torch.no_grad():
            test_logits = q3_model(torch.tensor(q3_ds.test_images, dtype=torch.float32))
            test_acc = float((test_logits.argmax(dim=1).numpy() == q3_ds.test_labels).mean())
        torch.save({
            "state_dict": q3_model.state_dict(),
            "val_acc": float(val_acc),
            "test_acc": test_acc,
        }, Q3_CKPT)
        print(f"      -> Đã lưu {Q3_CKPT} (val={val_acc*100:.2f}%, test={test_acc*100:.2f}%, {time.time()-t0:.1f}s)", flush=True)

    # --- Q5: DigitConvolutionalModel (200 ảnh MNIST nhỏ) ---
    if force or not os.path.exists(Q5_CKPT):
        print("[2/2] Đang huấn luyện Q5 DigitConvolutionalModel (200 ảnh MNIST nhỏ)...", flush=True)
        t0 = time.time()
        torch.manual_seed(42)
        np.random.seed(42)
        q5_model = models.DigitConvolutionalModel()
        q5_ds = backend.DigitClassificationDataset2(q5_model)
        train.Train_DigitConvolution(q5_model, q5_ds)
        val_acc = q5_ds.get_validation_accuracy()
        with torch.no_grad():
            test_logits = q5_model(torch.tensor(q5_ds.test_images, dtype=torch.float32))
            test_acc = float((test_logits.argmax(dim=1).numpy() == q5_ds.test_labels).mean())
        torch.save({
            "state_dict": q5_model.state_dict(),
            "val_acc": float(val_acc),
            "test_acc": test_acc,
        }, Q5_CKPT)
        print(f"      -> Đã lưu {Q5_CKPT} (val={val_acc*100:.2f}%, test={test_acc*100:.2f}%, {time.time()-t0:.1f}s)", flush=True)


def load_models():
    """Nạp 2 mô hình Q3 MLP và Q5 CNN từ checkpoint (tự train nếu chưa tồn tại)."""
    if not (os.path.exists(Q3_CKPT) and os.path.exists(Q5_CKPT)):
        train_and_save_models(force=False)

    q3_ckpt = torch.load(Q3_CKPT, map_location="cpu", weights_only=True)
    q3_model = models.DigitClassificationModel()
    q3_model.load_state_dict(q3_ckpt["state_dict"])
    q3_model.eval()

    q5_ckpt = torch.load(Q5_CKPT, map_location="cpu", weights_only=True)
    q5_model = models.DigitConvolutionalModel()
    q5_model.load_state_dict(q5_ckpt["state_dict"])
    q5_model.eval()

    return (q3_model, q3_ckpt), (q5_model, q5_ckpt)


def preprocess_paint_to_mnist(image_path: str, force_invert: str = "auto"):
    """
    Chuyển ảnh vẽ từ MS Paint (kích thước bất kỳ, nền trắng/đen) sang tensor chuẩn MNIST:
      - Shape: (1, 784) float32 trong [0.0, 1.0], nền đen (0.0), nét trắng (1.0).
      - Crop khung bao + giữ tỷ lệ vào hộp 20x20 + căn giữa theo trọng tâm khối lượng vào 28x28.
    Trả về: (tensor_1x784, img_28x28_np, orig_rgb_pil, info_dict)
    """
    orig = Image.open(image_path)
    # Xử lý ảnh PNG có nền trong suốt (RGBA) -> ghép lên nền trắng trước khi chuyển xám
    if orig.mode in ("RGBA", "LA") or (orig.mode == "P" and "transparency" in orig.info):
        rgba = orig.convert("RGBA")
        white_bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        orig_rgb = Image.alpha_composite(white_bg, rgba).convert("RGB")
    else:
        orig_rgb = orig.convert("RGB")

    gray = np.asarray(orig_rgb.convert("L"), dtype=np.float32)

    # 1) Tự động phát hiện nền sáng (MS Paint mặc định nền trắng) vs nền tối (MNIST)
    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    border_mean = float(border.mean())
    if force_invert == "yes" or (force_invert == "auto" and border_mean > 127.0):
        arr = 255.0 - gray
        inverted = True
    else:
        arr = gray.copy()
        inverted = False

    # 2) Khử nhiễu nền nhẹ (ảnh nén JPG hoặc viền xám mờ)
    bg_floor = np.percentile(arr, 10)
    arr = np.clip(arr - bg_floor, 0.0, 255.0)
    max_val = float(arr.max())
    if max_val < 15.0:
        raise ValueError(f"Ảnh '{image_path}' gần như trống (không tìm thấy nét chữ rõ ràng)!")
    arr = (arr / max_val) * 255.0
    arr[arr < 20.0] = 0.0

    # 3) Tìm Bounding Box vừa khít nét chữ
    ys, xs = np.where(arr > 25.0)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = arr[y0:y1, x0:x1]
    ch, cw = crop.shape

    # 4) Nếu vẽ nét quá mảnh trên canvas lớn (vd bút 1-2px trên ảnh 300x300), làm dày nhẹ trước khi thu nhỏ
    max_dim = max(ch, cw)
    crop_pil = Image.fromarray(crop.astype(np.uint8), mode="L")
    if max_dim >= 80:
        ink_ratio = float((crop > 40.0).mean())
        if ink_ratio < 0.14:
            k = 3 if max_dim < 200 else 5
            crop_pil = crop_pil.filter(ImageFilter.MaxFilter(size=k))

    # 5) Thu nhỏ giữ nguyên tỷ lệ vào hộp 20x20 (chuẩn MNIST chính thức)
    scale = 20.0 / max_dim
    new_w = max(1, int(round(cw * scale)))
    new_h = max(1, int(round(ch * scale)))
    resized = crop_pil.resize((new_w, new_h), Image.Resampling.LANCZOS)
    resized_np = np.asarray(resized, dtype=np.float32)

    # 6) Đặt vào khung 28x28 rồi căn chỉnh theo Trọng tâm Khối lượng (Center of Mass) về (13.5, 13.5)
    canvas = np.zeros((28, 28), dtype=np.float32)
    top = (28 - new_h) // 2
    left = (28 - new_w) // 2
    canvas[top:top + new_h, left:left + new_w] = resized_np

    total_mass = float(canvas.sum())
    if total_mass > 0:
        yy, xx = np.indices((28, 28))
        cy = float((yy * canvas).sum() / total_mass)
        cx = float((xx * canvas).sum() / total_mass)
        shift_y = int(round(13.5 - cy))
        shift_x = int(round(13.5 - cx))
        shifted = np.zeros_like(canvas)
        for r in range(28):
            nr = r + shift_y
            if 0 <= nr < 28:
                for c in range(28):
                    nc = c + shift_x
                    if 0 <= nc < 28:
                        shifted[nr, nc] = canvas[r, c]
        canvas = shifted

    # Làm mịn nhẹ giống anti-aliasing của MNIST & chuẩn hóa đúng [0.0, 1.0]
    if canvas.max() > 0:
        canvas = canvas / float(canvas.max())

    tensor_in = torch.tensor(canvas.reshape(1, 784), dtype=torch.float32)
    info = {
        "orig_size": orig_rgb.size,
        "border_mean": round(border_mean, 1),
        "inverted": inverted,
        "bbox": (x0, y0, x1, y1),
        "scaled_box": (new_w, new_h),
    }
    return tensor_in, canvas, orig_rgb, info


def predict_and_display(image_path: str, q3_bundle, q5_bundle, force_invert="auto", save_vis=True, show_gui=True):
    q3_model, q3_meta = q3_bundle
    q5_model, q5_meta = q5_bundle

    x_in, img28, orig_rgb, info = preprocess_paint_to_mnist(image_path, force_invert=force_invert)

    with torch.no_grad():
        q3_probs = F.softmax(q3_model(x_in), dim=1).squeeze(0).numpy()
        q5_probs = F.softmax(q5_model(x_in), dim=1).squeeze(0).numpy()

    q3_pred = int(np.argmax(q3_probs))
    q5_pred = int(np.argmax(q5_probs))

    print("\n" + "=" * 68)
    print(f"Ảnh đầu vào : {image_path}")
    print(f"Căn chỉnh   : gốc {info['orig_size']} | viền TB={info['border_mean']} | "
          f"đảo màu={'CÓ (trắng→đen)' if info['inverted'] else 'KHÔNG'} | "
          f"crop→20x20={info['scaled_box']} → căn trọng tâm 28x28")
    print("-" * 68)
    print(f"  [Q3 MLP - 60k train, test={q3_meta['test_acc']*100:.2f}%]  "
          f"Dự đoán: >>> SỐ {q3_pred} <<<  (độ tin cậy: {q3_probs[q3_pred]*100:.2f}%)")
    top3_q3 = np.argsort(q3_probs)[::-1][:3]
    print("     Top-3 Q3:", " | ".join(f"Số {d}: {q3_probs[d]*100:.1f}%" for d in top3_q3))

    print(f"  [Q5 CNN - 200 train, test={q5_meta['test_acc']*100:.2f}%]  "
          f"Dự đoán: >>> SỐ {q5_pred} <<<  (độ tin cậy: {q5_probs[q5_pred]*100:.2f}%)")
    top3_q5 = np.argsort(q5_probs)[::-1][:3]
    print("     Top-3 Q5:", " | ".join(f"Số {d}: {q5_probs[d]*100:.1f}%" for d in top3_q5))
    print("=" * 68)

    if save_vis or show_gui:
        import matplotlib
        if not show_gui:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.0))
        fig.suptitle(
            f"Dự đoán ảnh Paint: Q3 MLP → Số {q3_pred} ({q3_probs[q3_pred]*100:.1f}%)  |  "
            f"Q5 CNN → Số {q5_pred} ({q5_probs[q5_pred]*100:.1f}%)",
            fontsize=12, fontweight="bold",
        )

        axes[0].imshow(orig_rgb)
        axes[0].set_title(f"1. Ảnh gốc ({info['orig_size'][0]}x{info['orig_size'][1]})")
        axes[0].axis("off")

        axes[1].imshow(img28, cmap="gray", vmin=0.0, vmax=1.0)
        axes[1].set_title("2. Sau chỉnh Domain MNIST (28x28)")
        axes[1].axis("off")

        digits = np.arange(10)
        w = 0.38
        axes[2].bar(digits - w / 2, q3_probs * 100, width=w, label=f"Q3 MLP (→ {q3_pred})", color="#2563eb")
        axes[2].bar(digits + w / 2, q5_probs * 100, width=w, label=f"Q5 CNN (→ {q5_pred})", color="#10b981")
        axes[2].set_xticks(digits)
        axes[2].set_ylim(0, 108)
        axes[2].set_ylabel("Xác suất (%)")
        axes[2].set_xlabel("Chữ số (0–9)")
        axes[2].set_title("3. Phân phối xác suất Softmax")
        axes[2].legend(fontsize=8.5)
        axes[2].grid(axis="y", alpha=0.3)

        plt.tight_layout()
        if save_vis:
            out_dir = os.path.join(HERE, "paint_predictions")
            os.makedirs(out_dir, exist_ok=True)
            base = os.path.splitext(os.path.basename(image_path))[0]
            out_path = os.path.join(out_dir, f"{base}_pred.png")
            plt.savefig(out_path, dpi=140)
            print(f"  -> Đã lưu ảnh minh họa kết quả tại: {out_path}")
        if show_gui:
            plt.show()
        else:
            plt.close(fig)

    return q3_pred, q3_probs, q5_pred, q5_probs


def pick_files_dialog():
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk()
    root.withdraw()
    paths = filedialog.askopenfilenames(
        title="Chọn ảnh chữ số bạn vẽ từ MS Paint",
        filetypes=[("Ảnh (PNG/JPG/BMP)", "*.png;*.jpg;*.jpeg;*.bmp;*.webp"), ("Tất cả file", "*.*")],
    )
    root.destroy()
    return list(paths)


def main():
    parser = argparse.ArgumentParser(description="Test ảnh vẽ tay từ MS Paint trên mô hình Project 5 (Q3 MLP & Q5 CNN)")
    parser.add_argument("images", nargs="*", help="Đường dẫn tới 1 hoặc nhiều ảnh (hoặc thư mục chứa ảnh). Bỏ trống để mở hộp thoại chọn file.")
    parser.add_argument("--train-only", action="store_true", help="Chỉ huấn luyện và lưu checkpoint Q3 & Q5.")
    parser.add_argument("--retrain", action="store_true", help="Huấn luyện lại từ đầu và ghi đè checkpoint cũ.")
    parser.add_argument("--invert", choices=["auto", "yes", "no"], default="auto", help="Đảo màu nền trắng→đen (mặc định: auto).")
    parser.add_argument("--no-gui", action="store_true", help="Không mở cửa sổ matplotlib (chỉ in kết quả và lưu file PNG).")
    args = parser.parse_args()

    if args.retrain or args.train_only:
        train_and_save_models(force=args.retrain)
        if args.train_only:
            return

    q3_bundle, q5_bundle = load_models()

    # Thu thập danh sách ảnh
    targets = []
    if args.images:
        exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
        for p in args.images:
            if os.path.isdir(p):
                for fn in sorted(os.listdir(p)):
                    if os.path.splitext(fn)[1].lower() in exts:
                        targets.append(os.path.join(p, fn))
            else:
                targets.append(p)
    else:
        print("Đang mở hộp thoại chọn ảnh MS Paint...")
        targets = pick_files_dialog()

    if not targets:
        print("Chưa chọn ảnh nào. Ví dụ chạy: python experiments/test_paint_digit.py anh_so_5.png")
        return

    for img_path in targets:
        predict_and_display(
            img_path,
            q3_bundle,
            q5_bundle,
            force_invert=args.invert,
            save_vis=True,
            show_gui=not args.no_gui,
        )


if __name__ == "__main__":
    main()
