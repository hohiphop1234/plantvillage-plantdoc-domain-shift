"""
Phase 0 / Bước mapping — Sinh template class_mapping.csv

Đọc pv_classes.csv (38) + pd_classes.csv (28) — nếu chưa có thì tự scan
PV_ROOT/PD_ROOT — và sinh template đúng schema PLAN_v4.md §4:
  pv_class, pd_class, crop, disease_concept, mapping_type, reason,
  reviewer_A, reviewer_B, resolution, n_pv, n_pd

Chạy trên Kaggle: sửa PV_ROOT/PD_ROOT cho khớp dataset đã attach.
"""

from pathlib import Path
import csv, re, collections

PV_ROOT = Path("/kaggle/input/plantvillage-dataset/color")
PD_ROOT = Path("/kaggle/input/plantdoc-dataset")
OUT = Path("/kaggle/working")

# nếu chạy local thì đổi OUT về thư mục hiện tại
if not OUT.exists():
    OUT = Path(".")

PV_CLASSES_CSV = OUT / "pv_classes.csv"
PD_CLASSES_CSV = OUT / "pd_classes.csv"

CROPS = ["apple","blueberry","cherry","corn","maize","grape","orange",
         "peach","pepper","bell","potato","raspberry","soybean","squash",
         "strawberry","tomato"]

def normalize(s): return re.sub(r"[^a-z0-9]+"," ", s.lower()).strip()
def crop_of(name):
    n = normalize(name)
    for c in CROPS:
        if c in n: return c
    return n.split()[0] if n else ""
def disease_part(name):
    n = normalize(name)
    c = crop_of(name)
    # bỏ crop khỏi tên để so phần bệnh
    return re.sub(rf"\b{re.escape(c)}\b","", n).strip()

def jaccard(a,b):
    sa, sb = set(a.split()), set(b.split())
    if not sa or not sb: return 0
    return len(sa & sb) / len(sa | sb)

# --- 1. load counts ---
def load_or_scan():
    pv_counts, pd_counts = {}, {}
    if PV_CLASSES_CSV.exists():
        with PV_CLASSES_CSV.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                pv_counts[r["pv_class"]] = int(r.get("n", r.get("n_pv", 0)))
    else:
        for p in PV_ROOT.rglob("*"):
            if p.suffix.lower() in {".jpg",".jpeg",".png"}:
                pv_counts[p.parent.name] = pv_counts.get(p.parent.name, 0) + 1
    if PD_CLASSES_CSV.exists():
        with PD_CLASSES_CSV.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                k = r.get("pd_class", r.get("class",""))
                pd_counts[k] = int(r.get("n", r.get("n_pd", 0)))
    else:
        for p in PD_ROOT.rglob("*"):
            if p.suffix.lower() in {".jpg",".jpeg",".png"}:
                # bỏ tầng train/test
                pd_counts[p.parent.name] = pd_counts.get(p.parent.name, 0) + 1
    return pv_counts, pd_counts

pv_counts, pd_counts = load_or_scan()
print(f"PV: {len(pv_counts)} lớp · {sum(pv_counts.values()):,} ảnh")
print(f"PD: {len(pd_counts)} lớp · {sum(pd_counts.values()):,} ảnh")

# --- 2. gợi ý pd_class cho mỗi pv_class ---
pd_names = list(pd_counts.keys())
rows = []
for pv in sorted(pv_counts):
    dp = disease_part(pv)
    # tìm pd có Jaccard cao nhất trên phần bệnh + cùng crop thì ưu tiên
    best, best_s = "", -1
    pv_crop = crop_of(pv)
    for pd in pd_names:
        s = jaccard(dp, disease_part(pd))
        if crop_of(pd) == pv_crop:
            s += 0.15  # bonus cùng crop
        if s > best_s:
            best, best_s = pd, s
    # ngưỡng gợi ý thấp -> để trống nếu không chắc
    suggested = best if best_s >= 0.25 else ""
    mtype = "exact" if best_s >= 0.8 else ("approximate" if best_s >= 0.25 else "")
    rows.append([pv, suggested, pv_crop, dp, mtype, "", "", "", "", pv_counts[pv], pd_counts.get(suggested,"") if suggested else ""])

# --- 3. ghi ---
out = OUT / "class_mapping.csv"
with out.open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["pv_class","pd_class","crop","disease_concept","mapping_type","reason","reviewer_A","reviewer_B","resolution","n_pv","n_pd"])
    w.writerows(rows)

print(f"\nĐã ghi -> {out} ({len(rows)} dòng)")
print(f"{'pv_class':<50} {'pd_class gợi ý':<40} {'type'}")
for r in rows[:12]:
    print(f"{r[0]:<50} {r[1]:<40} {r[4]}")
if len(rows) > 12:
    print(f"... và {len(rows)-12} dòng nữa")

n_suggest = sum(1 for r in rows if r[4] in ("exact","approximate"))
print(f"\nGợi ý exact+approximate: {n_suggest}/{len(rows)} (gate cần >=10 sau khi 2 người chốt resolution)")
print("Tiếp: điền reviewer_A (exact/approximate/excluded + reason), gửi cho B điền reviewer_B, chốt resolution.")
print("Sau khi chốt: lấy danh sách pv_class có resolution != excluded -> gán vào MAPPED_CLASSES trong 05_make_pv_split.py và chạy lại.")
