"""
Phase 0 / Bước 2 — Kiểm tra PlantDoc và xuất danh sách lớp.

MỤC ĐÍCH:
  1. Đếm ảnh/lớp — biết ngay có đủ cho thang budget {0,20,50,100,200,400,800,all} không
  2. Xuất pd_classes.csv để điền class_mapping.csv ở bước 3
  3. Phát hiện ảnh lỗi và ảnh quá nhỏ (PLAN_v4.md §4 yêu cầu loại < 64px)

CÁCH DÙNG: giống bước 1 — attach dataset PlantDoc, sửa PD_ROOT, chạy.
"""

from pathlib import Path
from PIL import Image
import collections
import csv

# ---------------------------------------------------------------- CONFIG
PD_ROOT = Path("/kaggle/input/plantdoc-dataset")   # sửa cho khớp
OUT = Path("/kaggle/working")
MIN_SIDE = 64          # PLAN_v4.md §4: loại ảnh < 64px

# ---------------------------------------------------------------- LOCATE
if not PD_ROOT.exists():
    raise SystemExit(f"Không thấy {PD_ROOT}. Chạy `!ls /kaggle/input` để tìm path đúng.")

# Chặn lỗi trỏ sai dataset. PlantDoc ~2,600 ảnh / ~27 lớp; PlantVillage 54,305 / 38.
_name = str(PD_ROOT).lower()
if "plantvillage" in _name or any(
    (PD_ROOT / d).exists() for d in ("color", "grayscale", "segmented")
):
    raise SystemExit(
        f"PD_ROOT đang trỏ vào PlantVillage, không phải PlantDoc:\n  {PD_ROOT}\n"
        "Dấu hiệu: có thư mục color/grayscale/segmented.\n"
        "Attach dataset PlantDoc riêng rồi sửa PD_ROOT."
    )

# PlantDoc có nhiều layout: train/test chia sẵn, hoặc phẳng theo lớp.
subdirs = [d for d in PD_ROOT.iterdir() if d.is_dir()]
print(f"Thư mục con của {PD_ROOT.name}: {[d.name for d in subdirs]}")

# Gom mọi ảnh, lấy tên thư mục cha làm lớp
files = [p for p in PD_ROOT.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
if not files:
    raise SystemExit("Không thấy ảnh nào. Kiểm tra lại layout dataset.")

# Nếu có train/test chia sẵn, ghi nhận nhưng KHÔNG dùng split đó.
# PLAN_v4.md §4 yêu cầu tự split 40/60 sau khi dedup.
has_split = any(d.name.lower() in {"train", "test", "val", "valid"} for d in subdirs)
if has_split:
    print("\nLƯU Ý: dataset có train/test chia sẵn.")
    print("  -> KHÔNG dùng split đó. §4 yêu cầu tự split 40/60 sau dedup,")
    print("     vì split gốc không group-aware (có thể leak near-duplicate).")
    print("  -> Gộp hết lại rồi split lại từ đầu.")

print("=" * 70)
print(f"Tổng ảnh: {len(files):,}")

# ---------------------------------------------------------------- CLASS COUNT
per_class = collections.Counter(p.parent.name for p in files)
print(f"Số lớp  : {len(per_class)}")
print("=" * 70)

print(f"\n{'lớp':45s} {'#ảnh':>7s}")
print("-" * 54)
for c, n in per_class.most_common():
    flag = "  <-- ít" if n < 20 else ""
    print(f"{c[:45]:45s} {n:>7,}{flag}")

# ---------------------------------------------------------------- INTEGRITY
print("\n--- Kiểm ảnh lỗi và ảnh nhỏ ---")
broken, small, sizes = [], [], []
for p in files:
    try:
        with Image.open(p) as im:
            w, h = im.size
            im.verify()
        sizes.append((w, h))
        if min(w, h) < MIN_SIDE:
            small.append((p, w, h))
    except Exception as e:
        broken.append((p, type(e).__name__))

print(f"  ảnh lỗi/không đọc được : {len(broken)}")
print(f"  ảnh < {MIN_SIDE}px          : {len(small)}")
if sizes:
    ws = sorted(w for w, _ in sizes)
    hs = sorted(h for _, h in sizes)
    mid = len(ws) // 2
    print(f"  kích thước median      : {ws[mid]} x {hs[mid]}")
    print(f"  nhỏ nhất               : {min(ws)} x {min(hs)}")

for p, err in broken[:5]:
    print(f"    LỖI {err}: {p.name}")

# ---------------------------------------------------------------- BUDGET FEASIBILITY
n_usable = len(files) - len(broken) - len(small)
n_test = int(n_usable * 0.40)
n_pool = n_usable - n_test
n_val = int(n_pool * 0.15)
n_fit = n_pool - n_val

if n_usable > 20000:
    print("\n" + "!" * 70)
    print(f"BẤT THƯỜNG: {n_usable:,} ảnh dùng được.")
    print("PlantDoc chỉ có ~2,600 ảnh. Gần như chắc chắn PD_ROOT trỏ sai dataset,")
    print("hoặc đang đếm lặp nhiều biến thể của cùng một bộ ảnh.")
    print("Kiểm lại trước khi tin các số dưới đây.")
    print("!" * 70)

print("\n" + "=" * 70)
print("KIỂM TÍNH KHẢ THI CỦA THANG BUDGET (§4, §6)")
print("=" * 70)
print(f"  ảnh dùng được      : {n_usable:,}")
print(f"  PD-test (40%)      : {n_test:,}  <- đóng băng")
print(f"  PD-pool (60%)      : {n_pool:,}")
print(f"    PD-val  (15%)    : {n_val:,}")
print(f"    PD-fit  (85%)    : {n_fit:,}  <- nguồn lấy budget")

print(f"\n  Thang budget §6: {{0, 20, 50, 100, 200, 400, 800, all}}")
if n_fit >= 800:
    print(f"  -> ĐỦ. PD-fit {n_fit:,} >= 800, dùng thang gốc.")
else:
    print(f"  -> KHÔNG ĐỦ cho mức 800 (PD-fit chỉ {n_fit:,}).")
    print("  -> Dùng thang dự phòng §12: {0,10,20,40,80,160,all}")
    print("     hoặc chỉnh lại cho khớp, ghi rõ trong luận văn.")

n_cls = len(per_class)
print(f"\n  Số lớp PD: {n_cls}. Budget nhỏ hơn số lớp thì không đủ 1 ảnh/lớp:")
for b in [20, 50, 100]:
    if b < n_cls:
        print(f"    budget {b} < {n_cls} lớp -> phải dùng class-balanced sampling (§6)")

# ---------------------------------------------------------------- DUMP
out_csv = OUT / "pd_classes.csv"
with out_csv.open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["pd_class", "n_images"])
    for c, n in sorted(per_class.items()):
        w.writerow([c, n])
print(f"\nĐã ghi -> {out_csv}")

if broken or small:
    out_bad = OUT / "pd_excluded_raw.csv"
    with out_bad.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "reason", "detail"])
        for p, err in broken:
            w.writerow([str(p.relative_to(PD_ROOT)), "unreadable", err])
        for p, ww, hh in small:
            w.writerow([str(p.relative_to(PD_ROOT)), "too_small", f"{ww}x{hh}"])
    print(f"Đã ghi danh sách loại -> {out_bad}")
    print("  -> Giữ file này, nó là bằng chứng cho mục preprocessing trong luận văn.")
