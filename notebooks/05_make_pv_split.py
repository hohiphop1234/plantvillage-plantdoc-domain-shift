"""
Phase 0 / Bước 2 — Sinh pv_split.csv. ĐÂY LÀ FILE UNBLOCK NGƯỜI B.

Dựa trên kết luận đã chốt:
  - leaf ID từ tên file phủ 3.6% -> vẫn group, vì chi phí bằng 0
  - 21 group trùng byte-for-byte -> loại trước khi split
  - StratifiedGroupKFold: giữ cân bằng lớp VÀ không xé group

Output: pv_split.csv (image_id, pv_class, leaf_key, split) + SHA256 để tái lập.

CÁCH DÙNG: attach PlantVillage, sửa MAPPED_CLASSES nếu đã chốt mapping, chạy.
~5 phút (phần chậm là MD5 của 1,528 ảnh trong group >1).
"""

from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold
import collections, csv, hashlib, re
import numpy as np

def find_input(*patterns):
    """Kaggle mount mới: /kaggle/input/datasets/<owner>/<slug>/…; mount cũ: /kaggle/input/<slug>/…"""
    for pat in patterns:
        hits = sorted(Path("/kaggle/input").glob(pat))
        if hits:
            return hits[0]
    return None

PV_ROOT = find_input("datasets/*/plantvillage-dataset/color", "plantvillage-dataset/color",
                     "datasets/*/plantvillage-dataset/*/color", "**/plantvillage*/color")
assert PV_ROOT and PV_ROOT.is_dir(), "Không tìm thấy thư mục PlantVillage 'color' — attach abdallahalidev/plantvillage-dataset"
print("PV_ROOT =", PV_ROOT)
OUT = Path("/kaggle/working")
SEED = 42
RATIO = (0.70, 0.15, 0.15)          # train / val / test

# Để None = dùng cả 38 lớp. Sau khi chốt class_mapping.csv, thay bằng list lớp đã map.
#
# QUAN TRỌNG: PHẢI CHẠY LẠI script này sau khi chốt mapping.
# Split 38 lớp rồi cắt xuống ~27 KHÔNG tương đương split trực tiếp 27 lớp:
# tỉ lệ 70/15/15 được StratifiedGroupKFold cân trên toàn bộ tập, cắt bớt lớp
# sau đó làm lệch tỉ lệ của các lớp còn lại. Chạy lại thì SHA256 đổi -> cập nhật
# DATA_PROVENANCE.md và upload lại Kaggle Dataset (tăng version, đừng ghi đè).
MAPPED_CLASSES = None

# v4.3: danh sách lớp PHẢI lấy từ file do 08_check_mapping.py sinh ra (mapped_classes.txt), không gõ tay.
# Attach file đó vào notebook và sửa đường dẫn dưới đây. Để None nếu cố ý chạy 38 lớp.
MAPPED_CLASSES_FILE = (find_input("datasets/*/class-mapping-v2/mapped_classes.txt", "class-mapping-v2/mapped_classes.txt",
                                  "**/mapped_classes.txt")
                       or Path("/kaggle/input/class-mapping-v2/mapped_classes.txt"))
if MAPPED_CLASSES_FILE is None:
    print("MAPPED_CLASSES_FILE = None → split cả 38 lớp")
elif MAPPED_CLASSES_FILE.exists():
    MAPPED_CLASSES = [l.strip() for l in MAPPED_CLASSES_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"MAPPED_CLASSES: {len(MAPPED_CLASSES)} lớp từ {MAPPED_CLASSES_FILE} "
          f"(SHA256 {hashlib.sha256(MAPPED_CLASSES_FILE.read_bytes()).hexdigest()[:16]}…) → ghi vào DATA_PROVENANCE.md")
else:
    raise SystemExit(f"Không thấy {MAPPED_CLASSES_FILE}. Chạy 08_check_mapping.py trước, hoặc đặt "
                     "MAPPED_CLASSES_FILE = None nếu cố ý split 38 lớp.")

RE_DAY = re.compile(r"\s*\bday\s*\d+\s*$", re.I)
RE_COPY = re.compile(r"\s*\bcopy\b.*$", re.I)


def leaf_key(stem):
    k = stem.split("___", 1)[1] if "___" in stem else stem
    return RE_DAY.sub("", RE_COPY.sub("", k)).strip()


# ------------------------------------------------------------ 1. SCAN
files = [p for p in PV_ROOT.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
if MAPPED_CLASSES:
    files = [p for p in files if p.parent.name in set(MAPPED_CLASSES)]
print(f"Ảnh đầu vào: {len(files):,} · lớp: {len({p.parent.name for p in files})}")
if MAPPED_CLASSES:
    missing = set(MAPPED_CLASSES) - {p.parent.name for p in files}
    assert not missing, f"{len(missing)} lớp trong mapped_classes.txt không có ảnh trong {PV_ROOT}: {sorted(missing)}"

groups = collections.defaultdict(list)
for p in files:
    groups[(p.parent.name, leaf_key(p.stem))].append(p)

# ------------------------------------------------------------ 2. LOẠI TRÙNG BYTE
# Chỉ hash trong các group >1 ảnh: duplicate byte-identical không thể nằm ngoài đó
# (tên chuẩn hóa khác nhau thì gần như chắc là ảnh khác).
dropped = []
for key, paths in groups.items():
    if len(paths) < 2:
        continue
    by_md5 = collections.defaultdict(list)
    for p in paths:
        by_md5[hashlib.md5(p.read_bytes()).hexdigest()].append(p)
    keep = []
    for md5, ps in by_md5.items():
        ps = sorted(ps, key=lambda p: (len(p.name), p.name))
        keep.append(ps[0])
        dropped.extend((p, ps[0]) for p in ps[1:])
    groups[key] = keep

print(f"Loại trùng byte : {len(dropped)} ảnh")
files = [p for ps in groups.values() for p in ps]
print(f"Còn lại         : {len(files):,} ảnh · {len(groups):,} group")

# ------------------------------------------------------------ 3. SPLIT
X = np.arange(len(files))
y = np.array([p.parent.name for p in files])
g = np.array([f"{p.parent.name}||{leaf_key(p.stem)}" for p in files])

# test trước: 15% -> n_splits = round(1/0.15) ~ 7 (1/7 = 14.3%, lệch 0.7%, chấp nhận)
sgk = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SEED)
rest_i, test_i = next(sgk.split(X, y, g))

# val từ phần còn lại: cần 15/85 = 17.6% -> n_splits ~ 6 (16.7%)
sgk2 = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=SEED)
tr_rel, val_rel = next(sgk2.split(rest_i, y[rest_i], g[rest_i]))
train_i, val_i = rest_i[tr_rel], rest_i[val_rel]

split_of = {}
for name, idx in (("train", train_i), ("val", val_i), ("test", test_i)):
    for i in idx:
        split_of[i] = name

# ------------------------------------------------------------ 4. ASSERT
gt, gv, gs = set(g[train_i]), set(g[val_i]), set(g[test_i])
assert not (gt & gv), f"RÒ RỈ train/val: {len(gt & gv)} group"
assert not (gt & gs), f"RÒ RỈ train/test: {len(gt & gs)} group"
assert not (gv & gs), f"RÒ RỈ val/test: {len(gv & gs)} group"
assert len(split_of) == len(files), "có ảnh chưa được gán split"
print("\nASSERT PASS: không group nào xuyên split, mọi ảnh đã gán.")

n = len(files)
print(f"\n{'split':<8}{'ảnh':>8}{'%':>7}{'group':>8}")
for name, idx in (("train", train_i), ("val", val_i), ("test", test_i)):
    print(f"{name:<8}{len(idx):>8}{len(idx)/n*100:>6.1f}%{len(set(g[idx])):>8}")

# Cân bằng lớp: lớp lệch nhiều nhất so với tỉ lệ toàn cục
print(f"\n--- 5 lớp lệch tỉ lệ nhiều nhất (kiểm stratify) ---")
dev = []
for c in sorted(set(y)):
    m = y == c
    fr = [sum(1 for i in idx if y[i] == c) / m.sum() for idx in (train_i, val_i, test_i)]
    dev.append((max(abs(a - b) for a, b in zip(fr, RATIO)), c, fr))
for d, c, fr in sorted(dev, reverse=True)[:5]:
    print(f"  {c:<46} {fr[0]:.2f}/{fr[1]:.2f}/{fr[2]:.2f}  lệch {d:.3f}")
worst = max(d for d, _, _ in dev)
print(f"  lệch tối đa {worst:.3f}" + ("  OK" if worst < 0.08 else "  CAO — xem lại"))

# ------------------------------------------------------------ 5. DUMP
out = OUT / "pv_split.csv"
with out.open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["image_id", "pv_class", "leaf_key", "group_size", "split"])
    for i, p in enumerate(files):
        k = leaf_key(p.stem)
        w.writerow([p.name, p.parent.name, k, len(groups[(p.parent.name, k)]), split_of[i]])

drop_out = OUT / "pv_duplicate_report.csv"
with drop_out.open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["dropped_file", "kept_file", "pv_class", "reason"])
    for d, k in dropped:
        w.writerow([d.name, k.name, d.parent.name, "byte_identical_md5"])

sha = hashlib.sha256(out.read_bytes()).hexdigest()
print(f"\nĐã ghi -> {out}")
print(f"         {drop_out}  ({len(dropped)} dòng)")
print(f"\nSHA256 pv_split.csv:\n  {sha}")
print(f"SEED = {SEED}  ·  ghi cả hai vào DATA_PROVENANCE.md")
print("\nBƯỚC TIẾP: upload pv_split.csv thành Kaggle Dataset, gửi slug cho Người B.")
