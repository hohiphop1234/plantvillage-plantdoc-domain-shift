#!/usr/bin/env python3
"""
08_check_mapping.py — kiểm tra + chốt class mapping PV ↔ PD (PLAN_v4 v4.3 §0.2, §4)

Chỉ dùng thư viện chuẩn Python → chạy được ở máy local lẫn Kaggle, không cần pandas.

Ba chế độ:

  1) Sinh template cho hai reviewer điền ĐỘC LẬP:
       python 08_check_mapping.py --make-templates --out-dir .
     → mapping_v2_A.csv, mapping_v2_B.csv (38 dòng PV, cột pd_class/mapping_type/reason để trống)

  2) Kiểm tra MỘT file mapping (vd. bản v1 cũ):
       python 08_check_mapping.py --single class_mapping.csv

  3) Gộp hai file độc lập → mapping chốt + agreement + class list cho code:
       python 08_check_mapping.py --a mapping_v2_A.csv --b mapping_v2_B.csv --out-dir . \
           --write-class-list ../B_person/src/class_list.py

     Sinh:
       class_mapping_v2.csv      mapping chốt (luật bảo thủ §4) + cột của từng reviewer
       mapping_agreement.md      raw agreement, Cohen's kappa, danh sách bất đồng
       mapped_classes.txt        danh sách lớp PV, mỗi dòng một lớp (cho 05_make_pv_split.py)
       class_list.py             (nếu có --write-class-list) nguồn DUY NHẤT cho danh sách lớp trong code

Mã thoát: 0 = không có lỗi (có thể có cảnh báo) · 1 = có lỗi, KHÔNG được dùng mapping này.

Luật kiểm tra (lỗi = E, cảnh báo = W):
  E  pv_class thiếu / trùng / không có trong 38 lớp PV
  E  pd_class không có trong 28 lớp PD, hoặc là lớp đã loại (n < 10)
  E  dòng exact/approximate nhưng không có pd_class
  E  ghép khác cây (vd. Apple → grape)
  E  nhiều lớp PV ghép vào cùng một pd_class (mapping phải 1:1)
  W  healthy ↔ lớp có tên bệnh, hoặc bệnh ↔ lớp healthy của PD
  W  lớp PV healthy bị loại trong khi PD có lớp healthy cùng cây chưa ai ghép
  W  dòng excluded mà vẫn điền pd_class
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import sys
from pathlib import Path

# ───────────────────────────── dữ liệu đã probe ở Phase 0 ─────────────────────────────
# PlantVillage color, 38 lớp (n = số ảnh)
PV_CLASSES = {
    "Apple___Apple_scab": 630, "Apple___Black_rot": 621, "Apple___Cedar_apple_rust": 275,
    "Apple___healthy": 1645, "Blueberry___healthy": 1502,
    "Cherry_(including_sour)___Powdery_mildew": 1052, "Cherry_(including_sour)___healthy": 854,
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": 513, "Corn_(maize)___Common_rust_": 1192,
    "Corn_(maize)___Northern_Leaf_Blight": 985, "Corn_(maize)___healthy": 1162,
    "Grape___Black_rot": 1180, "Grape___Esca_(Black_Measles)": 1383,
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": 1076, "Grape___healthy": 423,
    "Orange___Haunglongbing_(Citrus_greening)": 5507, "Peach___Bacterial_spot": 2297,
    "Peach___healthy": 360, "Pepper,_bell___Bacterial_spot": 997, "Pepper,_bell___healthy": 1478,
    "Potato___Early_blight": 1000, "Potato___Late_blight": 1000, "Potato___healthy": 152,
    "Raspberry___healthy": 371, "Soybean___healthy": 5090, "Squash___Powdery_mildew": 1835,
    "Strawberry___Leaf_scorch": 1109, "Strawberry___healthy": 456,
    "Tomato___Bacterial_spot": 2127, "Tomato___Early_blight": 1000, "Tomato___Late_blight": 1909,
    "Tomato___Leaf_Mold": 952, "Tomato___Septoria_leaf_spot": 1771,
    "Tomato___Spider_mites Two-spotted_spider_mite": 1676, "Tomato___Target_Spot": 1404,
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": 5357, "Tomato___Tomato_mosaic_virus": 373,
    "Tomato___healthy": 1591,
}

# PlantDoc classification, 28 lớp (probe 01_probe_plantdoc.py, 2,922 ảnh)
PD_CLASSES_ALL = {
    "Tomato_leaf_yellow_virus": 238, "Potato_leaf_late_blight": 208, "Corn_leaf_blight": 194,
    "Potato_leaf_early_blight": 171, "Tomato_Septoria_leaf_spot": 157,
    "Squash_Powdery_mildew_leaf": 130, "Raspberry_leaf": 119, "Blueberry_leaf": 117,
    "Corn_rust_leaf": 117, "Peach_leaf": 112, "Tomato_leaf_late_blight": 111,
    "Tomato_leaf_bacterial_spot": 110, "Apple_rust_leaf": 106, "Strawberry_leaf": 96,
    "Apple_Scab_Leaf": 93, "Tomato_mold_leaf": 91, "Tomato_Early_blight_leaf": 88,
    "Apple_leaf": 88, "Bell_pepper_leaf_spot": 83, "grape_leaf_black_rot": 79, "grape_leaf": 75,
    "Corn_Gray_leaf_spot": 67, "Soyabean_leaf": 65, "Cherry_leaf": 57,
    "Tomato_leaf_mosaic_virus": 54, "Tomato_leaf": 52, "Bell_pepper_leaf": 42,
    "Tomato_two_spotted_spider_mites_leaf": 2,
}
PD_EXCLUDED = {"Tomato_two_spotted_spider_mites_leaf"}  # < 10 ảnh, loại ở Phase 0 (06_freeze_pd_test.py)
PD_CLASSES = {k: v for k, v in PD_CLASSES_ALL.items() if k not in PD_EXCLUDED}  # 27 lớp label space

TYPES = ("exact", "approximate", "excluded")

# ───────────────────────────── chuẩn hóa tên cây / healthy ─────────────────────────────
PV_CROP = {"cherry_(including_sour)": "cherry", "corn_(maize)": "corn", "pepper,_bell": "pepper"}
PD_CROP = {"bell": "pepper", "soyabean": "soybean"}
CROP_TOKENS = {"apple", "blueberry", "cherry", "corn", "grape", "peach", "bell", "pepper",
               "potato", "raspberry", "soyabean", "soybean", "squash", "strawberry", "tomato"}


def pv_crop(c: str) -> str:
    p = c.split("___", 1)[0].lower()
    return PV_CROP.get(p, p)


def pd_crop(c: str) -> str:
    p = c.split("_", 1)[0].lower()
    return PD_CROP.get(p, p)


def pv_is_healthy(c: str) -> bool:
    return c.endswith("___healthy")


def pd_is_healthy(c: str) -> bool:
    """Quy ước PlantDoc: lớp không có tên bệnh (chỉ <crop>_leaf) là lá khỏe."""
    rest = [t for t in c.lower().split("_") if t not in CROP_TOKENS]
    return rest == ["leaf"]


# ───────────────────────────── đọc / ghi file ─────────────────────────────
def norm(s) -> str:
    return (s or "").strip()


def read_mapping(path: Path, type_col_candidates=("mapping_type", "resolution")) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"{path}: file rỗng")
    cols = rows[0].keys()
    type_col = next((c for c in type_col_candidates if c in cols), None)
    if type_col is None or "pv_class" not in cols or "pd_class" not in cols:
        raise SystemExit(f"{path}: cần cột pv_class, pd_class và một trong {type_col_candidates}. "
                         f"Đang có: {list(cols)}")
    out = []
    for r in rows:
        pv = norm(r.get("pv_class"))
        if not pv:
            continue
        out.append({"pv_class": pv, "pd_class": norm(r.get("pd_class")),
                    "type": norm(r.get(type_col)).lower(), "reason": norm(r.get("reason"))})
    return out


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ───────────────────────────── kiểm tra ─────────────────────────────
def validate(rows: list[dict], label: str) -> tuple[list[str], list[str]]:
    errors, warns = [], []
    seen = collections.Counter(r["pv_class"] for r in rows)
    for pv, n in seen.items():
        if pv not in PV_CLASSES:
            errors.append(f"[{label}] pv_class lạ (không có trong 38 lớp PV): {pv!r}")
        if n > 1:
            errors.append(f"[{label}] pv_class lặp {n} lần: {pv}")
    for pv in PV_CLASSES:
        if pv not in seen:
            errors.append(f"[{label}] thiếu dòng cho pv_class: {pv}")

    targets = collections.defaultdict(list)
    for r in rows:
        pv, pd, t = r["pv_class"], r["pd_class"], r["type"]
        if t not in TYPES:
            errors.append(f"[{label}] {pv}: mapping_type phải là exact/approximate/excluded, đang là {t!r}")
            continue
        if t == "excluded":
            if pd:
                warns.append(f"[{label}] {pv}: excluded nhưng vẫn điền pd_class={pd} (sẽ bị bỏ qua)")
            continue
        if not pd:
            errors.append(f"[{label}] {pv}: {t} nhưng không có pd_class")
            continue
        if pd in PD_EXCLUDED:
            errors.append(f"[{label}] {pv} → {pd}: lớp PD này đã bị loại ở Phase 0 (< 10 ảnh)")
            continue
        if pd not in PD_CLASSES:
            errors.append(f"[{label}] {pv} → {pd!r}: không có trong 27 lớp PD (sai chính tả?)")
            continue
        if pv_crop(pv) != pd_crop(pd):
            errors.append(f"[{label}] {pv} → {pd}: KHÁC CÂY ({pv_crop(pv)} ≠ {pd_crop(pd)})")
        if pv_is_healthy(pv) and not pd_is_healthy(pd):
            warns.append(f"[{label}] {pv} → {pd}: PV healthy nhưng lớp PD có tên bệnh")
        if not pv_is_healthy(pv) and pd_is_healthy(pd):
            warns.append(f"[{label}] {pv} → {pd}: PV là bệnh nhưng {pd} là lớp HEALTHY của PD "
                         "(quy ước: không có tên bệnh = lá khỏe)")
        targets[pd].append(pv)

    for pd, pvs in targets.items():
        if len(pvs) > 1:
            errors.append(f"[{label}] {len(pvs)} lớp PV cùng ghép vào {pd}: {pvs} — mapping phải 1:1")

    mapped_pd = set(targets)
    for r in rows:
        pv = r["pv_class"]
        if r["type"] == "excluded" and pv_is_healthy(pv) and pv in PV_CLASSES:
            cands = [pd for pd in PD_CLASSES if pd_is_healthy(pd) and pd_crop(pd) == pv_crop(pv)
                     and pd not in mapped_pd]
            if cands:
                warns.append(f"[{label}] {pv} bị excluded nhưng PD có lớp healthy cùng cây chưa ai ghép: "
                             f"{cands} ({sum(PD_CLASSES[c] for c in cands)} ảnh). "
                             f"Lý do đang ghi: {r['reason']!r}")
    return errors, warns


def coverage(rows: list[dict]) -> dict:
    mapped = [r for r in rows if r["type"] in ("exact", "approximate") and r["pd_class"] in PD_CLASSES]
    pd_cov = {r["pd_class"] for r in mapped}
    exact_pd = {r["pd_class"] for r in mapped if r["type"] == "exact"}
    n_all = sum(PD_CLASSES.values())
    return {
        "n_mapped_pv": len(mapped),
        "n_exact": sum(r["type"] == "exact" for r in mapped),
        "n_approx": sum(r["type"] == "approximate" for r in mapped),
        "pd_covered": sorted(pd_cov),
        "pd_uncovered": sorted(set(PD_CLASSES) - pd_cov),
        "pd_img_covered": sum(PD_CLASSES[c] for c in pd_cov),
        "pd_img_exact": sum(PD_CLASSES[c] for c in exact_pd),
        "pd_img_total": n_all,
        "pv_img_mapped": sum(PV_CLASSES.get(r["pv_class"], 0) for r in mapped),
    }


def print_report(rows, errors, warns, title):
    cov = coverage(rows)
    print("=" * 78)
    print(title)
    print("=" * 78)
    print(f"Lớp PV được ghép : {cov['n_mapped_pv']}  (exact {cov['n_exact']} · approximate {cov['n_approx']})"
          f"  · {cov['pv_img_mapped']:,} ảnh PV")
    print(f"Lớp PD được phủ  : {len(cov['pd_covered'])}/27 · {cov['pd_img_covered']:,}/{cov['pd_img_total']:,} ảnh "
          f"({cov['pd_img_covered'] / cov['pd_img_total']:.1%})  · exact subset {cov['pd_img_exact']:,} ảnh")
    if cov["pd_uncovered"]:
        print("Lớp PD KHÔNG có lớp PV tương ứng (ảnh PD-test của các lớp này model không thể đoán đúng):")
        for c in cov["pd_uncovered"]:
            print(f"    {c:<40} {PD_CLASSES[c]:>4} ảnh")
    print(f"\nLỖI ({len(errors)}):")
    for e in errors:
        print("  ✗ " + e)
    print(f"\nCẢNH BÁO ({len(warns)}):")
    for w in warns:
        print("  ! " + w)
    print()
    return cov


# ───────────────────────────── gộp hai reviewer ─────────────────────────────
def resolve(a_rows, b_rows):
    """Luật bảo thủ PLAN §4."""
    A = {r["pv_class"]: r for r in a_rows}
    B = {r["pv_class"]: r for r in b_rows}
    out = []
    for pv in PV_CLASSES:
        a, b = A.get(pv), B.get(pv)
        ta, tb = (a or {}).get("type", ""), (b or {}).get("type", "")
        pa = (a or {}).get("pd_class", "") if ta != "excluded" else ""
        pb = (b or {}).get("pd_class", "") if tb != "excluded" else ""
        if "excluded" in (ta, tb):
            res, pd, why = "excluded", "", "ít nhất một reviewer ghi excluded"
        elif pa != pb:
            res, pd, why = "excluded", "", f"bất đồng pd_class (A={pa or '-'}, B={pb or '-'})"
        elif ta == tb == "exact":
            res, pd, why = "exact", pa, "cả hai ghi exact"
        else:
            res, pd, why = "approximate", pa, "một bên approximate → lấy approximate"
        out.append({
            "pv_class": pv, "pd_class": pd, "resolution": res, "resolution_rule": why,
            "pd_class_A": pa, "type_A": ta, "reason_A": (a or {}).get("reason", ""),
            "pd_class_B": pb, "type_B": tb, "reason_B": (b or {}).get("reason", ""),
            "crop": pv_crop(pv), "n_pv": PV_CLASSES[pv], "n_pd": PD_CLASSES.get(pd, "") if pd else "",
        })
    return out


def decision(r, side):
    t = r[f"type_{side}"]
    return "excluded" if t == "excluded" else f"{t}:{r[f'pd_class_{side}']}"


def cohen_kappa(x, y):
    n = len(x)
    if n == 0:
        return float("nan")
    po = sum(a == b for a, b in zip(x, y)) / n
    cx, cy = collections.Counter(x), collections.Counter(y)
    pe = sum(cx[k] * cy.get(k, 0) for k in cx) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def write_agreement(resolved, path: Path, a_path: Path, b_path: Path):
    full_a = [decision(r, "A") for r in resolved]
    full_b = [decision(r, "B") for r in resolved]
    type_a = [r["type_A"] for r in resolved]
    type_b = [r["type_B"] for r in resolved]
    raw_full = sum(a == b for a, b in zip(full_a, full_b)) / len(resolved)
    raw_type = sum(a == b for a, b in zip(type_a, type_b)) / len(resolved)
    k_full = cohen_kappa(full_a, full_b)
    k_type = cohen_kappa(type_a, type_b)
    dis = [r for r, a, b in zip(resolved, full_a, full_b) if a != b]
    pd_dis = [r for r in dis if r["type_A"] != "excluded" and r["type_B"] != "excluded"
              and r["pd_class_A"] != r["pd_class_B"]]
    cnt_a = collections.Counter(type_a)
    cnt_b = collections.Counter(type_b)
    cnt_r = collections.Counter(r["resolution"] for r in resolved)
    L = [
        "# Mapping agreement (PLAN §4 — số liệu cho Chương 3)", "",
        f"- File A: `{a_path.name}` · SHA256 `{sha256(a_path)}`",
        f"- File B: `{b_path.name}` · SHA256 `{sha256(b_path)}`", "",
        "| | exact | approximate | excluded |", "|---|---|---|---|",
        f"| Reviewer A | {cnt_a['exact']} | {cnt_a['approximate']} | {cnt_a['excluded']} |",
        f"| Reviewer B | {cnt_b['exact']} | {cnt_b['approximate']} | {cnt_b['excluded']} |",
        f"| **Chốt (luật bảo thủ)** | {cnt_r['exact']} | {cnt_r['approximate']} | {cnt_r['excluded']} |", "",
        "| Chỉ số | Giá trị |", "|---|---|",
        f"| Raw agreement — quyết định đầy đủ (pd_class + loại) | {raw_full:.3f} ({sum(a == b for a, b in zip(full_a, full_b))}/{len(resolved)}) |",
        f"| Cohen's kappa — quyết định đầy đủ | {k_full:.3f} |",
        f"| Raw agreement — chỉ loại (exact/approx/excluded) | {raw_type:.3f} |",
        f"| Cohen's kappa — chỉ loại | {k_type:.3f} |",
        f"| Số dòng bất đồng | {len(dis)} |",
        f"| Trong đó bất đồng về disease concept (pd_class khác nhau) | {len(pd_dis)} |", "",
    ]
    if len(pd_dis) > 2:
        L += ["> **> 2 lớp bất đồng về disease concept → theo PLAN §4 phải hỏi GVHD trước khi dùng.**", ""]
    if dis:
        L += ["## Các dòng bất đồng", "", "| pv_class | A | B | Chốt |", "|---|---|---|---|"]
        for r, a, b in zip(resolved, full_a, full_b):
            if a != b:
                L.append(f"| {r['pv_class']} | {a} | {b} | {r['resolution']} {r['pd_class']} |")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
    return raw_full, k_full, len(pd_dis)


def write_class_list(rows, path: Path, version: str, source_sha: str):
    mapped = [r for r in rows if r["type"] in ("exact", "approximate")]
    order = [pv for pv in PV_CLASSES if pv in {r["pv_class"] for r in mapped}]
    pv_to_pd = {r["pv_class"]: r["pd_class"] for r in mapped}
    exact = sorted(r["pv_class"] for r in mapped if r["type"] == "exact")
    pd_list = sorted(PD_CLASSES)
    q = repr
    L = [
        '"""',
        "src/class_list.py — FILE SINH TỰ ĐỘNG bởi notebooks/08_check_mapping.py. KHÔNG SỬA TAY.",
        "Nguồn duy nhất cho danh sách lớp trong toàn bộ code (PLAN v4.3 §0.2 / §4).",
        '"""',
        f"MAPPING_VERSION = {q(version)}",
        f"MAPPING_SHA256 = {q(source_sha)}",
        "",
        "# Lớp PV dùng để train, theo đúng thứ tự chỉ số lớp (class_idx)",
        "MAPPED_CLASSES = [",
        *[f"    {q(c)}," for c in order],
        "]",
        "",
        "# PV class -> PD class (None = lớp PV không có tương ứng PD)",
        "PV_TO_PD = {",
        *[f"    {q(c)}: {q(pv_to_pd[c])}," for c in order],
        "}",
        "",
        "# Lớp PV có resolution = exact (exact-match subset dùng cho kết quả chính)",
        "EXACT_PV = {",
        *[f"    {q(c)}," for c in exact],
        "}",
        "",
        "# Label space của PlantDoc (27 lớp, sau khi loại lớp < 10 ảnh). Thứ tự cố định = sorted().",
        "PD_CLASSES = [",
        *[f"    {q(c)}," for c in pd_list],
        "]",
        "",
    ]
    path.write_text("\n".join(L), encoding="utf-8")


# ───────────────────────────── main ─────────────────────────────
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--make-templates", action="store_true")
    ap.add_argument("--single", type=Path, help="kiểm tra một file mapping")
    ap.add_argument("--a", type=Path, help="file reviewer A")
    ap.add_argument("--b", type=Path, help="file reviewer B")
    ap.add_argument("--out-dir", type=Path, default=Path("."))
    ap.add_argument("--version", default="v2", help="nhãn phiên bản ghi vào class_list.py")
    ap.add_argument("--write-class-list", type=Path, help="đường dẫn src/class_list.py để ghi")
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass
    args = ap.parse_args()

    if args.make_templates:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        for who in ("A", "B"):
            p = args.out_dir / f"mapping_v2_{who}.csv"
            if p.exists():
                raise SystemExit(f"{p} đã tồn tại — không ghi đè file của reviewer.")
            with open(p, "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["pv_class", "n_pv", "pd_class", "mapping_type", "reason"])
                for pv, n in PV_CLASSES.items():
                    w.writerow([pv, n, "", "", ""])
            print(f"Đã tạo {p}")
        ref = args.out_dir / "pd_classes_reference.csv"
        with open(ref, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["pd_class", "n_pd", "status"])
            for c, n in sorted(PD_CLASSES_ALL.items()):
                w.writerow([c, n, "excluded (<10 ảnh)" if c in PD_EXCLUDED else "usable"])
        print(f"Đã tạo {ref} (danh sách 28 lớp PD để tra cứu — chép đúng chính tả)")
        print("\nQuy ước PlantDoc: lớp không có tên bệnh (vd. Apple_leaf, Tomato_leaf) là lá KHỎE.")
        print("mapping_type ∈ {exact, approximate, excluded}. A và B điền riêng, không xem file của nhau.")
        return 0

    if args.single:
        rows = read_mapping(args.single)
        errors, warns = validate(rows, args.single.name)
        print_report(rows, errors, warns, f"Kiểm tra {args.single}")
        if args.write_class_list:
            if errors:
                print("Có lỗi → KHÔNG ghi class_list.py")
                return 1
            write_class_list(rows, args.write_class_list, args.version, sha256(args.single))
            print(f"Đã ghi {args.write_class_list}")
        return 1 if errors else 0

    if args.a and args.b:
        a_rows, b_rows = read_mapping(args.a), read_mapping(args.b)
        ea, wa = validate(a_rows, "A")
        eb, wb = validate(b_rows, "B")
        # Lỗi định dạng (thiếu dòng, sai tên) ở từng file phải sửa trước khi gộp
        fmt = [e for e in ea + eb if "thiếu dòng" in e or "lạ" in e or "lặp" in e or "mapping_type phải" in e]
        if fmt:
            print("File reviewer sai định dạng, sửa trước khi gộp:")
            for e in fmt:
                print("  ✗ " + e)
            return 1
        print(f"(Lỗi nội dung trong file riêng: A {len(ea)} · B {len(eb)} — luật bảo thủ sẽ xử lý một phần; "
              "xem kết quả gộp bên dưới.)\n")
        resolved = resolve(a_rows, b_rows)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        out_csv = args.out_dir / "class_mapping_v2.csv"
        with open(out_csv, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(resolved[0].keys()))
            w.writeheader()
            w.writerows(resolved)
        raw, kappa, n_pd_dis = write_agreement(resolved, args.out_dir / "mapping_agreement.md", args.a, args.b)
        rows = [{"pv_class": r["pv_class"], "pd_class": r["pd_class"], "type": r["resolution"],
                 "reason": r["resolution_rule"]} for r in resolved]
        errors, warns = validate(rows, "CHỐT")
        print_report(rows, errors, warns, f"Mapping chốt → {out_csv}")
        print(f"Raw agreement {raw:.3f} · Cohen's kappa {kappa:.3f} → {args.out_dir / 'mapping_agreement.md'}")
        mapped = [r["pv_class"] for r in rows if r["type"] != "excluded"]
        (args.out_dir / "mapped_classes.txt").write_text("\n".join(mapped) + "\n", encoding="utf-8")
        print(f"Đã ghi {args.out_dir / 'mapped_classes.txt'} ({len(mapped)} lớp)")
        if n_pd_dis > 2:
            print("!! > 2 lớp bất đồng disease concept → hỏi GVHD (PLAN §4) trước khi dùng.")
        if errors:
            print("Mapping chốt còn LỖI → KHÔNG ghi class_list.py. Sửa file reviewer (ghi lý do) rồi chạy lại.")
            return 1
        if args.write_class_list:
            write_class_list(rows, args.write_class_list, args.version, sha256(out_csv))
            print(f"Đã ghi {args.write_class_list}")
        return 0

    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
