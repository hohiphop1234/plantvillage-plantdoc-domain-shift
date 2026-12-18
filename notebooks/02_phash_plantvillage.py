"""
Phase 0 / Bước 1b — pHash clustering trên PlantVillage.

TẠI SAO CÓ FILE NÀY:
Bước 1 cho thấy tên file PlantVillage KHÔNG mã hóa leaf-level group ID:
  - UUID trước '___' là per-image (54,305 group / 54,305 ảnh)
  - phần sau '___' cũng gần unique (52,093 group, max 3)
  - 'source code' cho 1,739 group nhưng max 9,560 ảnh/group -> đó là mã
    lab/nguồn, KHÔNG phải cùng một lá. Không dùng được để split.

Vì vậy PLAN_v4.md §4 phải chuyển sang phương án near-duplicate clustering.
Script này trả lời: PV có bao nhiêu near-duplicate, và clustering có tạo ra
group structure hợp lý (nhiều group nhỏ) hay không?

CÁCH DÙNG: attach PlantVillage, sửa PV_ROOT, chạy. Mất ~5-10 phút.
"""

from pathlib import Path
from PIL import Image
import numpy as np
import collections
import random
import csv

try:
    from scipy.fftpack import dct
except ImportError:
    raise SystemExit("Cần scipy. Trên Kaggle có sẵn; nếu thiếu: !pip install scipy")

# ---------------------------------------------------------------- CONFIG
PV_ROOT = Path("/kaggle/input/plantvillage-dataset/color")
OUT = Path("/kaggle/working")

# Kiểm trên vài lớp đại diện thay vì toàn bộ 54k ảnh (đủ để quyết định phương án).
# Chọn 1 lớp lớn, 1 lớp vừa, 1 lớp nhỏ.
PROBE_CLASSES = [
    "Potato___healthy",              # nhỏ nhất, 152 ảnh
    "Apple___Cedar_apple_rust",      # nhỏ, 275
    "Apple___Apple_scab",            # vừa, 630
]
HASH_SIZE = 8            # pHash 8x8 -> 64 bit
HAMMING_THRESHOLD = 6    # §4 dùng ngưỡng này
SEED = 0

random.seed(SEED)
np.random.seed(SEED)


# ---------------------------------------------------------------- pHash
def phash(path, hash_size=HASH_SIZE, highfreq_factor=4):
    """DCT-based perceptual hash. Trả về uint64 bitstring dạng np.ndarray bool."""
    img_size = hash_size * highfreq_factor
    with Image.open(path) as im:
        im = im.convert("L").resize((img_size, img_size), Image.Resampling.LANCZOS)
        pixels = np.asarray(im, dtype=np.float64)
    d = dct(dct(pixels, axis=0, norm="ortho"), axis=1, norm="ortho")
    low = d[:hash_size, :hash_size]
    med = np.median(low[1:, 1:])          # bỏ DC component khi tính median
    return (low > med).flatten()


def hamming_matrix(bits):
    """bits: (N, 64) bool -> (N, N) int khoảng cách Hamming."""
    b = bits.astype(np.uint8)
    # XOR từng cặp qua broadcasting rồi đếm bit khác nhau
    return (b[:, None, :] != b[None, :, :]).sum(axis=2)


def cluster_by_threshold(dist, thr):
    """Union-find đơn giản: gộp mọi cặp có dist <= thr vào cùng cluster."""
    n = len(dist)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    ii, jj = np.where(np.triu(dist <= thr, k=1))
    for a, b in zip(ii, jj):
        union(int(a), int(b))
    return [find(i) for i in range(n)]


# ---------------------------------------------------------------- RUN
if not PV_ROOT.exists():
    raise SystemExit(f"Không thấy {PV_ROOT}")

print("=" * 72)
print("pHash near-duplicate probe trên PlantVillage")
print(f"ngưỡng Hamming <= {HAMMING_THRESHOLD} (PLAN_v4.md §4)")
print("=" * 72)

all_rows = []
summary = []

for cls_name in PROBE_CLASSES:
    cdir = PV_ROOT / cls_name
    if not cdir.exists():
        print(f"\n[bỏ qua] không thấy lớp {cls_name}")
        continue

    files = sorted(p for p in cdir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not files:
        continue

    print(f"\n--- {cls_name} ({len(files)} ảnh) ---")
    bits = np.array([phash(p) for p in files])
    dist = hamming_matrix(bits)
    labels = cluster_by_threshold(dist, HAMMING_THRESHOLD)

    sizes = collections.Counter(collections.Counter(labels).values())
    n_cluster = len(set(labels))
    biggest = max(collections.Counter(labels).values())

    print(f"  cluster        : {n_cluster}")
    print(f"  ảnh/cluster    : {len(files)/n_cluster:.2f}")
    print(f"  cluster lớn nhất: {biggest} ảnh")
    print(f"  phân bố size   : {dict(sorted(sizes.items()))}")

    n_in_multi = sum(k * v for k, v in sizes.items() if k > 1)
    print(f"  ảnh nằm trong cluster >1: {n_in_multi} ({n_in_multi/len(files)*100:.1f}%)")

    summary.append((cls_name, len(files), n_cluster, len(files) / n_cluster, biggest))

    for p, lab in zip(files, labels):
        all_rows.append([cls_name, p.name, f"{cls_name}__c{lab}"])

# ---------------------------------------------------------------- VERDICT
print("\n" + "=" * 72)
print("VERDICT")
print("=" * 72)

if not summary:
    raise SystemExit("Không probe được lớp nào. Kiểm tra PROBE_CLASSES.")

avg_ratio = float(np.mean([s[3] for s in summary]))
max_cluster = max(s[4] for s in summary)
worst_frac = max(s[4] / s[1] for s in summary)

print(f"{'lớp':32s} {'#ảnh':>6s} {'#cluster':>9s} {'ảnh/cl':>7s} {'max':>5s}")
print("-" * 64)
for name, n, nc, ratio, big in summary:
    print(f"{name[:32]:32s} {n:>6,} {nc:>9,} {ratio:>7.2f} {big:>5,}")

print()
if avg_ratio < 1.15:
    print("PV gần như KHÔNG có near-duplicate ở ngưỡng này.")
    print("  -> Grouped split không cần thiết cho PV: mỗi ảnh là một lá khác nhau,")
    print("     hoặc pHash không bắt được biến thể (rotation/crop làm hash lệch nhiều).")
    print("  -> HÀNH ĐỘNG: thử lại với HAMMING_THRESHOLD = 10 và 14 trước khi kết luận.")
    print("     Nếu vẫn ~1.0, chuyển §4 sang stratified split thường + nêu limitation:")
    print('     "PlantVillage không cung cấp leaf-level identifier; không loại trừ được')
    print('      khả năng nhiều ảnh cùng một lá nằm ở các split khác nhau."')
elif max_cluster > 0.05 * min(s[1] for s in summary):
    print("Có cluster QUÁ LỚN -> pHash đang gộp các lá khác nhau nhưng trông giống nhau.")
    print(f"  cluster lớn nhất chiếm {worst_frac*100:.1f}% một lớp.")
    print("  -> HÀNH ĐỘNG: giảm ngưỡng xuống 4 rồi 2, chạy lại.")
else:
    print("CÓ group structure hợp lý: nhiều cluster nhỏ.")
    print(f"  trung bình {avg_ratio:.2f} ảnh/cluster, cluster lớn nhất {max_cluster}.")
    print("  -> Dùng cluster id làm group key cho pv_split.csv.")
    print("  -> Cập nhật §4: group key từ pHash clustering, KHÔNG từ tên file.")

print("\nLƯU Ý dù kết quả nào: khoảng 2,200 ảnh PV có tên kiểu 'X copy.jpg'")
print("trùng với 'X.jpg' (bước 1 cho max=3 ở key 'sau ___'). Phải loại,")
print("bất kể dùng group key nào.")

# ---------------------------------------------------------------- DUMP
if all_rows:
    out = OUT / "pv_phash_probe.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pv_class", "filename", "cluster_id"])
        w.writerows(all_rows)
    print(f"\nĐã ghi -> {out}")
