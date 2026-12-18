"""
Phase 0 / Bước 1 — Kiểm tra cấu trúc tên file PlantVillage.

MỤC ĐÍCH: trả lời MỘT câu hỏi duy nhất — có trích được group ID từ tên file
để làm grouped split (chống leakage) hay không?

PLAN_v4.md §4 giả định "group key = ID ảnh gốc trích từ tên file". Giả định này
CHƯA ĐƯỢC KIỂM. Các bản mirror PlantVillage trên Kaggle đặt tên khác nhau.
Nếu giả định sai, phải chuyển sang near-duplicate clustering trên PV và ghi rõ
là fallback — và phải biết điều đó HÔM NAY, không phải lúc Stage B.

CÁCH DÙNG:
  1. Tạo notebook mới trên Kaggle
  2. Add Data -> tìm "plantvillage dataset" -> attach
  3. Dán toàn bộ file này vào một cell, sửa PV_ROOT cho khớp, chạy
  4. Đọc phần VERDICT ở cuối output
"""

from pathlib import Path
import collections
import hashlib
import random
import csv

# ---------------------------------------------------------------- CONFIG
# Sửa cho khớp dataset bạn attach. Chạy `!ls /kaggle/input` để xem tên thật.
PV_ROOT = Path("/kaggle/input/plantvillage-dataset/color")
OUT = Path("/kaggle/working")
N_SAMPLE_SHOW = 25          # số tên file in ra xem mắt thường
N_SAMPLE_HASH = 2000        # số ảnh lấy mẫu để kiểm trùng lặp tuyệt đối
SEED = 0

random.seed(SEED)

# ---------------------------------------------------------------- LOAD
if not PV_ROOT.exists():
    raise SystemExit(
        f"Không thấy {PV_ROOT}\n"
        "Chạy `!ls /kaggle/input` rồi `!ls /kaggle/input/<ten-dataset>` để tìm path đúng."
    )

files = [p for p in PV_ROOT.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
classes = sorted({p.parent.name for p in files})

print("=" * 70)
print(f"Tổng ảnh : {len(files):,}")
print(f"Số lớp   : {len(classes)}")
print("=" * 70)

# ---------------------------------------------------------------- SAMPLE
print(f"\n--- {N_SAMPLE_SHOW} tên file ngẫu nhiên (xem mắt thường) ---")
for p in random.sample(files, min(N_SAMPLE_SHOW, len(files))):
    print(f"  {p.parent.name[:38]:38s} | {p.name}")

# ---------------------------------------------------------------- CANDIDATE KEYS
# Thử nhiều cách trích group key. Cách nào cho số group << số ảnh thì cách đó dùng được.
def key_full(stem):
    return stem

def key_before_sep(stem):
    # PlantVillage thường có dạng "<uuid>___<code> <number>"
    return stem.split("___")[0] if "___" in stem else stem

def key_after_sep(stem):
    return stem.split("___", 1)[1] if "___" in stem else stem

def key_source_code(stem):
    # phần chữ sau ___ nhưng bỏ số thứ tự ở cuối, vd "FREC_Scab 3335" -> "FREC_Scab"
    tail = key_after_sep(stem)
    return tail.rsplit(" ", 1)[0] if " " in tail else tail

CANDIDATES = {
    "full stem (không nhóm)": key_full,
    "trước '___' (uuid?)": key_before_sep,
    "sau '___'": key_after_sep,
    "source code (bỏ số cuối)": key_source_code,
}

print("\n--- Thử các cách trích group key ---")
print(f"{'cách trích':32s} {'#group':>9s} {'ảnh/group':>11s} {'max':>6s}")
print("-" * 62)

results = {}
for label, fn in CANDIDATES.items():
    counts = collections.Counter(fn(p.stem) for p in files)
    n_group = len(counts)
    avg = len(files) / n_group
    results[label] = (n_group, avg, max(counts.values()))
    print(f"{label:32s} {n_group:>9,} {avg:>11.2f} {max(counts.values()):>6,}")

# ---------------------------------------------------------------- DUP CHECK
print(f"\n--- Kiểm trùng lặp tuyệt đối trên {N_SAMPLE_HASH} ảnh mẫu ---")
sample = random.sample(files, min(N_SAMPLE_HASH, len(files)))
hashes = collections.Counter()
for p in sample:
    hashes[hashlib.md5(p.read_bytes()).hexdigest()] += 1
n_dup = sum(v - 1 for v in hashes.values() if v > 1)
print(f"  ảnh trùng byte-for-byte: {n_dup} / {len(sample)}")

# ---------------------------------------------------------------- VERDICT
print("\n" + "=" * 70)
print("VERDICT")
print("=" * 70)

best = max(
    ((lbl, v) for lbl, v in results.items() if lbl != "full stem (không nhóm)"),
    key=lambda kv: kv[1][1],
)
best_label, (best_n, best_avg, best_max) = best

if best_avg >= 1.5:
    print(f"CÓ group structure. Dùng: '{best_label}'")
    print(f"  -> {best_n:,} group, trung bình {best_avg:.2f} ảnh/group")
    print("  -> PLAN_v4.md §4 đúng như giả định. Grouped split làm được.")
    print("  -> BƯỚC TIẾP: viết script sinh pv_split.csv theo key này.")
else:
    print("KHÔNG có group structure trích được từ tên file.")
    print("  -> Giả định trong PLAN_v4.md §4 SAI. Phải dùng phương án thay thế:")
    print("     near-duplicate clustering trên PV (pHash) giống cách làm với PD,")
    print("     và ghi rõ trong luận văn đây là fallback + limitation.")
    print("  -> BƯỚC TIẾP: báo cho nhóm, cập nhật §4 trước 26/09.")

if n_dup > 0:
    print(f"\nCẢNH BÁO: có {n_dup} ảnh trùng tuyệt đối trong mẫu.")
    print("  -> Phải dedup PV, không chỉ PD. Thêm vào duplicate_report.csv.")

# ---------------------------------------------------------------- DUMP CLASS LIST
# Dùng cho bước 3: điền cột reviewer_A của class_mapping.csv
out_csv = OUT / "pv_classes.csv"
with out_csv.open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["pv_class", "n_images"])
    per_class = collections.Counter(p.parent.name for p in files)
    for c in classes:
        w.writerow([c, per_class[c]])

print(f"\nĐã ghi danh sách lớp -> {out_csv}")
print("Download file này về, dùng cho bước 3 (điền class_mapping.csv).")
