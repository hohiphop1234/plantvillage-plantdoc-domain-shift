#!/usr/bin/env python3
"""
09_resolve_pd_paths.py — CHỈ NGƯỜI A CHẠY (cần pd_test_manifest.csv).

Vấn đề: 06_freeze_pd_test.py ghi image_id = TÊN FILE, không ghi đường dẫn. Nếu PlantDoc có hai file
cùng lớp, cùng tên (vd. một trong train/ gốc, một trong test/ gốc), manifest không cho biết dòng nào là
file nào → loader có thể đưa cùng một file vào cả PD-fit lẫn PD-test.

Script này KHÔNG sửa hai file đã đóng băng (SHA giữ nguyên). Nó:
  1. Lập chỉ mục mọi ảnh dưới PD_ROOT theo (lớp, tên) + SHA256.
  2. Gán dòng PD-test theo cột sha256 có sẵn trong manifest (chính xác).
  3. Gán dòng PD-pool cho các file CÒN LẠI (không bị PD-test nhận).
  4. Báo: số (lớp, tên) trùng, số cặp ảnh byte-identical nằm vắt qua PD-test và PD-pool (rò rỉ thật).
  5. Ghi pd_pool_split_resolved.csv = pd_pool_split.csv + cột rel_path, sha256 → gửi cho B, dùng thay file cũ.

  python 09_resolve_pd_paths.py --pd-root /kaggle/input/... --pool pd_pool_split.csv \
      --test pd_test_manifest.csv --out pd_pool_split_resolved.csv
"""
import argparse, collections, csv, hashlib, os, sys
from pathlib import Path

EXT = {".jpg", ".jpeg", ".png"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pd-root", required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", default="pd_pool_split_resolved.csv")
    a = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    root = Path(a.pd_root)

    idx = collections.defaultdict(list)
    for d, _, fs in os.walk(root):
        for f in fs:
            if Path(f).suffix.lower() in EXT:
                p = Path(d) / f
                idx[(p.parent.name, f)].append(p)
    dup_keys = {k: v for k, v in idx.items() if len(v) > 1}
    print(f"Ảnh dưới PD_ROOT: {sum(len(v) for v in idx.values()):,} · (lớp, tên) trùng: {len(dup_keys)}")

    test = list(csv.DictReader(open(a.test, encoding="utf-8")))
    pool = list(csv.DictReader(open(a.pool, encoding="utf-8")))
    shas = {}

    def sha_of(p):
        if p not in shas:
            shas[p] = sha(p)
        return shas[p]

    claimed = set()
    for r in test:
        cands = idx.get((r["pd_class"], r["image_id"]), [])
        hit = [p for p in cands if sha_of(p) == r["sha256"]]
        if not hit:
            raise SystemExit(f"PD-test: không tìm thấy file có SHA khớp cho {r['pd_class']}/{r['image_id']}")
        claimed.add(hit[0])

    test_shas = {sha_of(p) for p in claimed}
    used = collections.Counter()
    out_rows, leak = [], []
    for r in pool:
        key = (r["pd_class"], r["image_id"])
        free = [p for p in idx.get(key, []) if p not in claimed]
        k = used[key]
        used[key] += 1
        if k >= len(free):
            raise SystemExit(f"PD-pool: hết file cho {key} sau khi trừ file của PD-test")
        p = free[k]
        h = sha_of(p)
        if h in test_shas:
            leak.append(f"{key[0]}/{key[1]}")
        out_rows.append({**r, "rel_path": p.relative_to(root).as_posix(), "sha256": h})

    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    print(f"Đã ghi {a.out} ({len(out_rows)} dòng, SHA256 {sha(a.out)[:16]}…)")
    amb_pool = sum(1 for r in pool if (r["pd_class"], r["image_id"]) in dup_keys)
    print(f"Dòng PD-pool thuộc (lớp, tên) trùng: {amb_pool} — đã gán đúng file nhờ loại trừ file của PD-test")
    if leak:
        print(f"!! {len(leak)} ảnh PD-pool BYTE-IDENTICAL với một ảnh PD-test (vd. {leak[:3]}).")
        print("   Đây là rò rỉ thật (PlantDoc có ảnh trùng giữa train/test gốc). Ghi vào duplicate_report "
              "và Limitations; cân nhắc loại các ảnh này khỏi PD-fit/PD-val.")
    else:
        print("Không có ảnh PD-pool nào trùng byte với PD-test.")


if __name__ == "__main__":
    main()
