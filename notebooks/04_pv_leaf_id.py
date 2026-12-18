"""
Phase 0 / Bước 1d — Tìm leaf-level group key THẬT trong PlantVillage.

PHÁT HIỆN TỪ BƯỚC 1c:
Tên file PV có chứa leaf ID đọc được:
    GHLB_PS Leaf 24 Day 13   -> lá 24, ảnh ngày 13
    GHLB_PS Leaf 24 Day 16   -> CÙNG lá 24, ngày 16   <-- stem KHÁC, lá GIỐNG
    GHLB2 Leaf 8677          -> lá 8677
Bước 1c gom theo stem giống hệt nên bỏ sót time-series. Script này bóc
" Day N" ra để gom đúng theo lá, và đo xem cấu trúc đó phủ bao nhiêu % dataset.

Đồng thời xuất contact sheet: mắt người quyết định duplicate (bỏ) vs
cùng-một-lá (giữ, buộc cùng split). pHash không làm được việc này vì nó
không bất biến với rotation/crop.

CÁCH DÙNG: attach PlantVillage, chạy. ~3 phút.
"""

from pathlib import Path
from PIL import Image
import collections, csv, re

PV_ROOT = Path("/kaggle/input/plantvillage-dataset/color")
OUT = Path("/kaggle/working")
SHEET = OUT / "leaf_pairs"
SHEET.mkdir(parents=True, exist_ok=True)

RE_DAY  = re.compile(r"\s*\bday\s*\d+\s*$", re.I)      # hậu tố thời gian
RE_COPY = re.compile(r"\s*\bcopy\b.*$", re.I)          # hậu tố copy
RE_LEAF = re.compile(r"\bleaf\s*([\d.]+)", re.I)       # có leaf number không?


def leaf_key(stem):
    """Key gom theo LÁ: bỏ UUID, bỏ 'copy', bỏ 'Day N'."""
    k = stem.split("___", 1)[1] if "___" in stem else stem
    k = RE_COPY.sub("", k)
    k = RE_DAY.sub("", k)
    return k.strip()


files = [p for p in PV_ROOT.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
print(f"Tổng ảnh: {len(files):,}")

groups = collections.defaultdict(list)
for p in files:
    groups[(p.parent.name, leaf_key(p.stem))].append(p)

sizes = collections.Counter(len(v) for v in groups.values())
multi = {k: v for k, v in groups.items() if len(v) > 1}
n_grouped = sum(len(v) for v in multi.values())

print(f"\n--- Gom theo leaf key (bỏ 'Day N') ---")
print(f"  số group          : {len(groups):,}")
print(f"  ảnh/group trung bình: {len(files)/len(groups):.2f}")
print(f"  group có >1 ảnh   : {len(multi):,}")
print(f"  ảnh nằm trong group >1: {n_grouped:,} ({n_grouped/len(files)*100:.1f}%)")
print(f"  phân bố size      : {dict(sorted(sizes.items())[:15])}")
print(f"  group lớn nhất    : {max(len(v) for v in groups.values())} ảnh")

print(f"\n--- 5 group lớn nhất ---")
for k, v in sorted(groups.items(), key=lambda kv: -len(kv[1]))[:5]:
    print(f"  {len(v):3d} ảnh  [{k[0]}]  {k[1]}")

# Độ phủ của pattern "Leaf N": phần nào của PV có leaf ID đọc được?
has_leaf = collections.Counter()
per_class = collections.defaultdict(lambda: [0, 0])
for p in files:
    ok = bool(RE_LEAF.search(leaf_key(p.stem)))
    has_leaf[ok] += 1
    per_class[p.parent.name][0] += 1
    per_class[p.parent.name][1] += int(ok)

cov = has_leaf[True] / len(files) * 100
print(f"\n--- Độ phủ pattern 'Leaf <số>' ---")
print(f"  ảnh CÓ leaf ID : {has_leaf[True]:,} ({cov:.1f}%)")
print(f"  ảnh KHÔNG có   : {has_leaf[False]:,} ({100-cov:.1f}%)")
print(f"  (lớp phủ 100% -> grouped split áp dụng được; lớp 0% -> stratified thường)")

print(f"\n{'lớp':<45} {'tổng':>6} {'có ID':>6} {'%':>6}")
for c, (tot, ok) in sorted(per_class.items(), key=lambda kv: -kv[1][1] / max(kv[1][0], 1)):
    print(f"{c:<45} {tot:>6} {ok:>6} {ok/tot*100:>5.0f}%")

# ------------------------------------------------- CONTACT SHEET
print(f"\n--- Xuất contact sheet để xem bằng mắt ---")
cands = sorted(multi.items(), key=lambda kv: -len(kv[1]))[:6] + \
        [kv for kv in multi.items() if len(kv[1]) == 2][:8]
for i, ((cls, key), paths) in enumerate(cands[:14]):
    ims = []
    for p in paths[:6]:
        try:
            with Image.open(p) as im:
                ims.append(im.convert("RGB").resize((256, 256)))
        except Exception:
            pass
    if len(ims) < 2:
        continue
    sheet = Image.new("RGB", (256 * len(ims), 256), "white")
    for j, im in enumerate(ims):
        sheet.paste(im, (256 * j, 0))
    safe = re.sub(r"[^\w.-]+", "_", key)[:40]
    sheet.save(SHEET / f"{i:02d}_{len(paths)}img_{safe}.jpg", quality=88)
print(f"  đã lưu {len(list(SHEET.glob('*.jpg')))} ảnh -> {SHEET}")
print("  MỞ RA XEM. Câu hỏi duy nhất: các ảnh trong cùng một strip là")
print("    (a) y hệt nhau        -> duplicate, loại bớt")
print("    (b) cùng một lá, khác góc/ngày -> GIỮ CẢ, buộc cùng split")
print("    (c) lá hoàn toàn khác -> key sai, không dùng để group")

# ------------------------------------------------- DUMP
out = OUT / "pv_leaf_groups.csv"
with out.open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["pv_class", "filename", "leaf_key", "group_size", "has_leaf_id"])
    for (cls, key), paths in sorted(groups.items()):
        for p in paths:
            w.writerow([cls, p.name, key, len(paths), int(bool(RE_LEAF.search(key)))])
print(f"\nĐã ghi -> {out}  ({len(files)} dòng)")

print("\n" + "=" * 70)
print("HƯỚNG DẪN ĐỌC")
print("=" * 70)
print(f"Nếu ảnh/group > 1.05 VÀ group lớn nhất < ~50 VÀ contact sheet cho (b):")
print("  -> PV CÓ leaf structure khai thác được. §4 dùng GroupShuffleSplit theo leaf_key")
print("     cho các lớp có ID, stratified thường cho các lớp còn lại. Nêu rõ tỉ lệ phủ.")
print("Nếu group lớn nhất hàng nghìn ảnh -> key vẫn đang gom theo lab, không theo lá.")
print("Nếu contact sheet cho (a) -> chỉ là duplicate: loại bớt rồi stratified thường.")
