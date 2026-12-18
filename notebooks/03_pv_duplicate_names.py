"""
Phase 0 / Bước 1c — Xác nhận giả thuyết "copy file" trong PlantVillage.

BỐI CẢNH:
Bước 1 cho thấy key "sau '___'" gom 54,305 ảnh thành 52,093 group, max 3.
=> có ~2,212 ảnh trùng stem với ảnh khác, đúng kiểu:
     RS_NLB 0759.jpg  và  RS_NLB 0759 copy.jpg
Bước 1b cho thấy pHash ngưỡng 6 chỉ bắt được ~1% -> hai nguồn bằng chứng lệch nhau.

Script này kiểm trực tiếp: các ảnh trùng stem có THỰC SỰ là duplicate không?
Chỉ hash ~2,200 ảnh nên chạy rất nhanh, và cho kết luận dứt khoát hơn là
nâng ngưỡng pHash toàn cục (nâng ngưỡng sẽ gộp sai các lá khác nhau).

CÁCH DÙNG: attach PlantVillage, chạy. ~1-2 phút.
"""

from pathlib import Path
from PIL import Image
import numpy as np
import collections
import hashlib
import csv

try:
    from scipy.fftpack import dct
except ImportError:
    raise SystemExit("Cần scipy (Kaggle có sẵn)")

PV_ROOT = Path("/kaggle/input/plantvillage-dataset/color")
OUT = Path("/kaggle/working")
HASH_SIZE = 8


def phash_bits(path, hash_size=HASH_SIZE, highfreq_factor=4):
    n = hash_size * highfreq_factor
    with Image.open(path) as im:
        im = im.convert("L").resize((n, n), Image.Resampling.LANCZOS)
        px = np.asarray(im, dtype=np.float64)
    d = dct(dct(px, axis=0, norm="ortho"), axis=1, norm="ortho")
    low = d[:hash_size, :hash_size]
    return (low > np.median(low[1:, 1:])).flatten()


def stem_key(stem):
    """Phần sau '___', đây là 'source code + số thứ tự' của PlantVillage."""
    return stem.split("___", 1)[1] if "___" in stem else stem


def norm_key(stem):
    """Như stem_key nhưng bỏ hậu tố copy -> gom 'X' với 'X copy', 'X copy 2'."""
    k = stem_key(stem).strip()
    low = k.lower()
    if " copy" in low:
        k = k[: low.index(" copy")].strip()
    return k


# ---------------------------------------------------------------- SCAN
files = [p for p in PV_ROOT.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
print(f"Tổng ảnh: {len(files):,}")

# Group theo key ĐÃ CHUẨN HÓA (bỏ hậu tố copy), trong cùng một lớp
groups = collections.defaultdict(list)
for p in files:
    groups[(p.parent.name, norm_key(p.stem))].append(p)

multi = {k: v for k, v in groups.items() if len(v) > 1}
n_extra = sum(len(v) - 1 for v in multi.values())

print(f"Group sau chuẩn hóa tên : {len(groups):,}")
print(f"Group có >1 ảnh         : {len(multi):,}")
print(f"Ảnh dư (sẽ loại)        : {n_extra:,}  ({n_extra/len(files)*100:.1f}%)")
print(f"Phân bố size            : {dict(sorted(collections.Counter(len(v) for v in multi.values()).items()))}")

if not multi:
    print("\nKhông có group nào >1. Không cần loại gì.")
    raise SystemExit(0)

print("\n--- 10 group ví dụ ---")
for k, v in list(multi.items())[:10]:
    print(f"  [{k[1]}]")
    for p in v:
        print(f"      {p.name}")

# ---------------------------------------------------------------- VERIFY
print("\n--- Kiểm các group này có thật là duplicate không ---")
dists, byte_same, rows = [], 0, []

for (cls, key), paths in multi.items():
    bits = [phash_bits(p) for p in paths]
    md5s = [hashlib.md5(p.read_bytes()).hexdigest() for p in paths]
    if len(set(md5s)) == 1:
        byte_same += 1
    d = max(
        int((bits[i] != bits[j]).sum())
        for i in range(len(bits))
        for j in range(i + 1, len(bits))
    )
    dists.append(d)
    keep = sorted(paths, key=lambda p: len(p.name))[0]      # tên ngắn nhất = bản gốc
    for p in paths:
        rows.append([cls, p.name, key, d, "keep" if p == keep else "drop"])

dists = np.array(dists)
print(f"  group trùng byte-for-byte : {byte_same} / {len(multi)}")
print(f"  pHash distance trong group: median {np.median(dists):.1f}, "
      f"mean {dists.mean():.1f}, max {dists.max()}")
print(f"  phân bố: {dict(sorted(collections.Counter(dists.tolist()).items())[:12])}")

near = int((dists <= 6).sum())
print(f"  group có distance <= 6    : {near}/{len(multi)} ({near/len(multi)*100:.0f}%)")

# ---------------------------------------------------------------- VERDICT
print("\n" + "=" * 70)
print("VERDICT")
print("=" * 70)

if np.median(dists) <= 6:
    print("XÁC NHẬN: các ảnh trùng stem là near-duplicate thật.")
    print(f"  -> Loại {n_extra:,} ảnh dư, giữ 1 ảnh/group (tên ngắn nhất).")
    print("  -> Ghi vào duplicate_report.csv, nêu trong mục preprocessing.")
    print("  -> Sau bước này PV coi như không còn duplicate: split stratified thường,")
    print("     KHÔNG cần grouped split (§4 phải sửa theo).")
else:
    print("KHÔNG xác nhận được: ảnh trùng stem lại khác nhau về nội dung.")
    print(f"  median pHash distance = {np.median(dists):.1f} (> 6)")
    print("  -> Có thể là ảnh khác nhau của CÙNG MỘT LÁ (nhiều góc chụp).")
    print("  -> Nếu vậy thì group theo stem là ĐÚNG cho grouped split:")
    print("     giữ cả hai ảnh nhưng buộc cùng một split.")
    print("  -> Xem ví dụ ở trên rồi tự quyết: duplicate (loại) hay same-leaf (group).")

# ---------------------------------------------------------------- DUMP
out = OUT / "pv_duplicate_names.csv"
with out.open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["pv_class", "filename", "norm_key", "phash_dist_in_group", "action"])
    w.writerows(rows)
print(f"\nĐã ghi -> {out}  ({len(rows)} dòng)")
print("File này là input cho pv_split.csv và là bằng chứng cho luận văn.")
