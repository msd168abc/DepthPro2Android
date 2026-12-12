import os, glob, cv2
import numpy as np

IBIMS_DIR = "/mnt/f/datasets/IBims-1/ibims1_core_raw/rgb"
MAKE3D_DIR = "/mnt/f/datasets/Make3D/Test134"
EXTRA_DIR = "/mnt/f/datasets/workstation"
OUT_DIR = "qnn_work/calib_raw"
H, W = 480, 640

os.makedirs(OUT_DIR, exist_ok=True)

def center_crop_4_3(img):
    h, w = img.shape[:2]
    target_ratio = 4.0 / 3.0
    if w / h > target_ratio:
        new_w = int(h * target_ratio)
        x0 = (w - new_w) // 2
        return img[:, x0:x0 + new_w]
    else:
        new_h = int(w / target_ratio)
        y0 = (h - new_h) // 2
        return img[y0:y0 + new_h, :]

# 1. 原有数据：均匀抽样 65 张 IBims-1 + 35 张 Make3D
ibims_all = sorted(glob.glob(os.path.join(IBIMS_DIR, "*.png")))
make3d_all = sorted(glob.glob(os.path.join(MAKE3D_DIR, "*.jpg")))

ibims_sel = [ibims_all[i] for i in np.linspace(0, len(ibims_all) - 1, 65, dtype=int)]
make3d_sel = [make3d_all[i] for i in np.linspace(0, len(make3d_all) - 1, 35, dtype=int)]

# 2. 补充数据：加载 workstation 目录下所有工位/近景图
extra_sel = []
for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"):
    extra_sel.extend(glob.glob(os.path.join(EXTRA_DIR, ext)))
extra_sel = sorted(extra_sel)

all_paths = ibims_sel + make3d_sel + extra_sel

list_path = "qnn_work/input_list.txt"
cnt = 0
with open(list_path, "w") as f:
    for p in all_paths:
        img = cv2.imread(p)
        if img is None:
            print(f"[Warn] Failed to read: {p}")
            continue
        if img.shape[0] != H or img.shape[1] != W:
            img = center_crop_4_3(img)
            img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        arr = (rgb.astype(np.float32) / 255.0)  # NHWC float32 [0, 1]
        raw_path = os.path.abspath(os.path.join(OUT_DIR, f"calib_{cnt:03d}.raw"))
        arr.tofile(raw_path)
        f.write(raw_path + "\n")
        cnt += 1

print(f"Done! Generated {cnt} calibration .raw files "
      f"({len(ibims_sel)} IBims-1 + {len(make3d_sel)} Make3D + {len(extra_sel)} Extra).")