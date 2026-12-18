"""
Phase 0 / Bước 3 — Đóng băng PD-test. CHỈ NGƯỜI A CHẠY, CHỈ MỘT LẦN.

Gộp train/ + test/ của PlantDoc, loại lớp < 10 ảnh, rồi split
  PD-test 40%  -> ĐÓNG BĂNG, không ai được train/tune trên đó
  PD-pool 60%  -> PD-val 15% của pool · PD-fit 85% của pool

Sinh 3 file:
  pd_test_manifest.csv  - danh sách PD-test + SHA256 từng ảnh + SHA256 toàn file
  pd_pool_split.csv     - PD-val / PD-fit (file này Người B được dùng)
  pd_excluded.csv       - lớp và ảnh bị loại, kèm lý do

SAU KHI CHẠY: SHA256 của manifest là con số phải xuất hiện trong luận văn.
Nếu về sau split đổi, SHA256 đổi -> phát hiện được ngay. Đó là mục đích.
"""

from pathlib import Path
from sklearn.model_selection import StratifiedShuffleSplit
import collections, csv, hashlib
import numpy as np

PD_ROOT = Path("/kaggle/input/plantdoc-dataset")     # sửa cho khớp dataset đã attach
OUT = Path("/kaggle/working")
SEED = 42
MIN_CLASS_SIZE = 10          # lớp < 10 ảnh: không stratify được test/val/fit
TEST_FRAC, VAL_FRAC_OF_POOL = 0.40, 0.15

# Chặn trỏ sai dataset (đã từng xảy ra: PD_ROOT trỏ vào PlantVillage).
if any((PD_ROOT / d).exists() for d in ("color", "grayscale", "segmented")):
    raise SystemExit(f"PD_ROOT đang trỏ vào PlantVillage:\n  {PD_ROOT}")

# ------------------------------------------------------------ 1. GỘP train + test
files = [p for p in PD_ROOT.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
print(f"Tổng ảnh (gộp cả train/ và test/ gốc): {len(files):,}")

# Lớp = tên thư mục cha. Bỏ qua tầng train/test ở giữa.
by_class = collections.defaultdict(list)
for p in files:
    by_class[p.parent.name].append(p)
print(f"Lớp tìm thấy: {len(by_class)}")

# --- FINGERPRINT: phải khớp đúng dataset đã probe ở bước 1 ---------------
# Mọi con số trong PLAN_v4.md (PD-fit 1,489, thang budget 27..864, 27 lớp sau
# khi loại lớp 2 ảnh) suy ra từ lần probe đó. PlantDoc có nhiều mirror Kaggle
# với số ảnh lệch nhau -> đổi mirror là plan sai hàng loạt, và sai âm thầm.
EXPECT_IMAGES, EXPECT_CLASSES = 2922, 28
if (len(files), len(by_class)) != (EXPECT_IMAGES, EXPECT_CLASSES):
    raise SystemExit(
        f"\nDATASET KHÔNG KHỚP BẢN ĐÃ PROBE.\n"
        f"  thấy     : {len(files):,} ảnh · {len(by_class)} lớp\n"
        f"  mong đợi : {EXPECT_IMAGES:,} ảnh · {EXPECT_CLASSES} lớp\n"
        f"  PD_ROOT  : {PD_ROOT}\n\n"
        "Hoặc bạn đang dùng mirror khác, hoặc đang dùng bản detection thay vì\n"
        "classification. Kiểm tra:\n"
        "  - bản classification: ảnh crop, xếp theo thư mục lớp, KHÔNG có .xml/.csv bbox\n"
        "  - bản detection: ảnh chung một thư mục + annotation toạ độ -> KHÔNG dùng được\n\n"
        "Nếu bản này ĐÚNG là bản bạn muốn dùng: chạy lại 01_probe_plantdoc.py,\n"
        "cập nhật EXPECT_* ở trên, rồi sửa lại PD-fit và thang budget trong\n"
        "PLAN_v4.md §4/§6 + DATA_PROVENANCE.md cho khớp."
    )
print(f"Fingerprint khớp bản đã probe ({EXPECT_IMAGES:,} ảnh · {EXPECT_CLASSES} lớp).")

# Bản detection lọt vào: có file annotation nằm cạnh ảnh.
n_ann = sum(1 for p in PD_ROOT.rglob("*") if p.suffix.lower() in {".xml", ".csv", ".json"})
if n_ann > 5:
    print(f"CẢNH BÁO: thấy {n_ann} file .xml/.csv/.json — có thể là bản detection. Kiểm tra lại.")

# ------------------------------------------------------------ 2. LOẠI LỚP NHỎ
small = {c: len(v) for c, v in by_class.items() if len(v) < MIN_CLASS_SIZE}
excluded_rows = []
for c, n in small.items():
    for p in by_class.pop(c):
        excluded_rows.append([p.name, c, n, f"n_pd < {MIN_CLASS_SIZE}, không đủ stratified split"])

print(f"\nLoại {len(small)} lớp < {MIN_CLASS_SIZE} ảnh:")
for c, n in sorted(small.items(), key=lambda kv: kv[1]):
    print(f"  {c:<50} {n} ảnh")

files = [p for v in by_class.values() for p in v]
print(f"\nLabel space thực tế: {len(by_class)} lớp · {len(files):,} ảnh")
print(f"  per-class: min {min(len(v) for v in by_class.values())} · "
      f"max {max(len(v) for v in by_class.values())}")

# ------------------------------------------------------------ 3. SPLIT
y = np.array([p.parent.name for p in files])
X = np.arange(len(files))

sss = StratifiedShuffleSplit(n_splits=1, test_size=TEST_FRAC, random_state=SEED)
pool_i, test_i = next(sss.split(X, y))

sss2 = StratifiedShuffleSplit(n_splits=1, test_size=VAL_FRAC_OF_POOL, random_state=SEED)
fit_rel, val_rel = next(sss2.split(pool_i, y[pool_i]))
fit_i, val_i = pool_i[fit_rel], pool_i[val_rel]

assert len(set(test_i) & set(pool_i)) == 0
assert len(test_i) + len(fit_i) + len(val_i) == len(files)
print("\nASSERT PASS: test và pool rời nhau, tổng khớp.")

print(f"\n{'split':<10}{'ảnh':>7}{'%':>7}{'lớp':>6}{'min/lớp':>9}")
for name, idx in (("PD-test", test_i), ("PD-val", val_i), ("PD-fit", fit_i)):
    cnt = collections.Counter(y[idx])
    print(f"{name:<10}{len(idx):>7}{len(idx)/len(files)*100:>6.1f}%"
          f"{len(cnt):>6}{min(cnt.values()):>9}")

# ------------------------------------------------------------ 4. MANIFEST + SHA256
man = OUT / "pd_test_manifest.csv"
with man.open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["image_id", "pd_class", "sha256"])
    for i in sorted(test_i, key=lambda i: files[i].name):
        p = files[i]
        w.writerow([p.name, p.parent.name, hashlib.sha256(p.read_bytes()).hexdigest()])

pool = OUT / "pd_pool_split.csv"
with pool.open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["image_id", "pd_class", "split"])
    for name, idx in (("PD-val", val_i), ("PD-fit", fit_i)):
        for i in sorted(idx, key=lambda i: files[i].name):
            w.writerow([files[i].name, files[i].parent.name, name])

exc = OUT / "pd_excluded.csv"
with exc.open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["image_id", "pd_class", "class_size", "reason"])
    w.writerows(excluded_rows)

sha_man = hashlib.sha256(man.read_bytes()).hexdigest()
sha_pool = hashlib.sha256(pool.read_bytes()).hexdigest()

print(f"\nĐã ghi:")
print(f"  {man}   ({len(test_i)} ảnh)")
print(f"  {pool}  ({len(val_i) + len(fit_i)} ảnh)")
print(f"  {exc}   ({len(excluded_rows)} ảnh)")
print(f"\nSHA256 pd_test_manifest.csv:\n  {sha_man}")
print(f"SHA256 pd_pool_split.csv:\n  {sha_pool}")

print("\n" + "=" * 70)
print("PD-TEST ĐÃ ĐÓNG BĂNG")
print("=" * 70)
print("1. Ghi SHA256 manifest vào DATA_PROVENANCE.md NGAY.")
print("2. Upload pd_pool_split.csv cho Người B. KHÔNG gửi pd_test_manifest.csv.")
print("3. Mọi lần đánh giá trên PD-test phải ghi một dòng vào test_unlock_log.md:")
print("     ngày · stage · model · lý do · ai chạy")
print("4. Theo §5 rule 5: chỉ Người A được đánh giá trên PD-test, tối đa 3 lần (Stage B).")
