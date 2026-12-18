"""
src/datasets.py — PV / PD dataset loading from split CSVs

- Danh sách lớp lấy từ src/class_list.py (sinh bởi notebooks/08_check_mapping.py) — KHÔNG gõ tay ở đây.
- ImagePathDataset: PV layout pv_root/pv_class/image_id. Trả (img, target) hoặc (img, target, image_id)
  khi return_id=True. Mặc định giữ 2 giá trị để engine.py / train_source.py chạy như cũ.
- PDDataset: PlantDoc layout pd_root/[train|test]/pd_class/image_id. Phân giải đường dẫn MỘT LẦN khi
  khởi tạo, và RAISE nếu thiếu ảnh (không bao giờ thay bằng ảnh giả — xem PLAN v4.3 §0.3).
"""
from __future__ import annotations

import collections
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from .class_list import MAPPED_CLASSES, PV_TO_PD, EXACT_PV, PD_CLASSES, MAPPING_VERSION  # noqa: F401

IMG_EXT = {".jpg", ".jpeg", ".png"}

# ── PV label space ─────────────────────────────────────────────
CLASS_TO_IDX = {c: i for i, c in enumerate(MAPPED_CLASSES)}
IDX_TO_CLASS = {i: c for i, c in enumerate(MAPPED_CLASSES)}
NUM_CLASSES = len(MAPPED_CLASSES)

# ── PD label space (27 lớp, cố định) ───────────────────────────
PD_CLASS_TO_IDX = {c: i for i, c in enumerate(PD_CLASSES)}
NUM_PD_CLASSES = len(PD_CLASSES)

# PV idx -> PD idx (-1 nếu lớp PV không có tương ứng PD)
PV_IDX_TO_PD_IDX = np.array(
    [PD_CLASS_TO_IDX.get(PV_TO_PD.get(c) or "", -1) for c in MAPPED_CLASSES], dtype=np.int64
)
# PD idx -> PV idx (-1 nếu không có lớp PV nào, hoặc nhiều lớp PV cùng ghép vào → không xác định duy nhất)
_pd_to_pv = collections.defaultdict(list)
for _pv_i, _pd_i in enumerate(PV_IDX_TO_PD_IDX):
    if _pd_i >= 0:
        _pd_to_pv[int(_pd_i)].append(_pv_i)
PD_IDX_TO_PV_IDX = np.array(
    [(_pd_to_pv[i][0] if len(_pd_to_pv[i]) == 1 else -1) for i in range(NUM_PD_CLASSES)], dtype=np.int64
)
# PD idx thuộc exact subset (có lớp PV exact ghép vào)
PD_EXACT_IDX = sorted({int(PV_IDX_TO_PD_IDX[CLASS_TO_IDX[c]]) for c in EXACT_PV
                       if c in CLASS_TO_IDX and PV_IDX_TO_PD_IDX[CLASS_TO_IDX[c]] >= 0})


def load_pv_split(csv_path) -> pd.DataFrame:
    df = pd.read_csv(csv_path, encoding="utf-8")
    allowed = set(MAPPED_CLASSES)
    if "pv_class" in df.columns:
        missing = allowed - set(df["pv_class"].unique())
        if missing:
            raise ValueError(
                f"pv_split thiếu {len(missing)} lớp có trong class_list.py ({MAPPING_VERSION}): "
                f"{sorted(missing)[:5]}... → split và class_list không cùng phiên bản mapping."
            )
        df = df[df["pv_class"].isin(allowed)].copy()
        df["class_idx"] = df["pv_class"].map(CLASS_TO_IDX).astype(int)
    return df


def load_pd_pool(csv_path) -> pd.DataFrame:
    return pd.read_csv(csv_path, encoding="utf-8")


def load_pd_manifest(csv_path, split: str | None = None) -> pd.DataFrame:
    """
    Đọc pd_pool_split.csv (cột split = PD-val/PD-fit) hoặc pd_test_manifest.csv (không có cột split).
    Thêm cột pd_label (0..26) và pv_label (-1 nếu không xác định).
    """
    df = pd.read_csv(csv_path, encoding="utf-8")
    for col in ("image_id", "pd_class"):
        if col not in df.columns:
            raise ValueError(f"{csv_path}: thiếu cột {col}. Đang có: {list(df.columns)}")
    if split is not None:
        if "split" not in df.columns:
            raise ValueError(f"{csv_path}: không có cột split để lọc '{split}'")
        df = df[df["split"] == split].copy()
        if len(df) == 0:
            raise ValueError(f"{csv_path}: không có dòng nào với split == {split!r}")
    unknown = set(df["pd_class"]) - set(PD_CLASSES)
    if unknown:
        raise ValueError(f"{csv_path}: pd_class không có trong label space 27 lớp: {sorted(unknown)}")
    df = df.reset_index(drop=True)
    df["pd_label"] = df["pd_class"].map(PD_CLASS_TO_IDX).astype(int)
    df["pv_label"] = PD_IDX_TO_PV_IDX[df["pd_label"].to_numpy()]
    return df


class ImagePathDataset(Dataset):
    """
    PV dataset: pv_root / pv_class / image_id (fallback: root / image_id).
    return_id=True → (img, target, image_id), ngược lại (img, target).
    """
    def __init__(self, df: pd.DataFrame, img_root: Path, transform=None,
                 target_col: str = "class_idx", id_col: str = "image_id",
                 class_col: str | None = None, return_id: bool = False):
        self.df = df.reset_index(drop=True)
        self.img_root = Path(img_root)
        self.transform = transform
        self.target_col = target_col
        self.id_col = id_col
        self.return_id = return_id
        if class_col is None:
            if "pv_class" in df.columns:
                self.class_col = "pv_class"
            elif "pd_class" in df.columns:
                self.class_col = "pd_class"
            else:
                self.class_col = None
        else:
            self.class_col = class_col

    def _resolve(self, row) -> Path:
        img_id = str(row[self.id_col])
        if self.class_col and pd.notna(row.get(self.class_col)):
            p = self.img_root / str(row[self.class_col]) / img_id
            if p.exists():
                return p
        p = self.img_root / img_id
        if p.exists():
            return p
        raise FileNotFoundError(
            f"Không tìm thấy ảnh {img_id!r} (lớp {row.get(self.class_col)!r}) dưới {self.img_root}. "
            "Kiểm tra --pv-root."
        )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(self._resolve(row)).convert("RGB")
        target = int(row[self.target_col])
        if self.transform:
            img = self.transform(img)
        if self.return_id:
            return img, target, str(row[self.id_col])
        return img, target


# ── PlantDoc ───────────────────────────────────────────────────
def _assert_not_plantvillage(root: Path):
    if any((root / d).exists() for d in ("color", "grayscale", "segmented")):
        raise ValueError(f"pd_root đang trỏ vào PlantVillage: {root}")


class PDImageIndex:
    """
    Quét pd_root MỘT LẦN, lập chỉ mục (pd_class, file name) -> [paths].
    Lớp = tên thư mục cha (giống 06_freeze_pd_test.py), bỏ qua tầng train/ test/.
    """
    def __init__(self, root):
        self.root = Path(root)
        if not self.root.is_dir():
            raise FileNotFoundError(f"pd_root không tồn tại: {self.root}")
        _assert_not_plantvillage(self.root)
        idx = collections.defaultdict(list)
        n = 0
        for dirpath, _dirs, files in os.walk(self.root):
            parent = Path(dirpath)
            for fn in files:
                if Path(fn).suffix.lower() in IMG_EXT:
                    idx[(parent.name, fn)].append(parent / fn)
                    n += 1
        for k in idx:
            idx[k].sort()
        self.index = dict(idx)
        self.n_images = n
        self.classes = sorted({k[0] for k in idx})
        if n == 0:
            raise FileNotFoundError(f"Không có ảnh nào dưới pd_root: {self.root}")

    def ambiguous_keys(self) -> list:
        return [k for k, v in self.index.items() if len(v) > 1]

    def resolve_df(self, df: pd.DataFrame) -> list[Path]:
        """
        Gán đường dẫn cho từng dòng manifest. Thứ tự ưu tiên:
          1. cột rel_path (đường dẫn tương đối dưới pd_root) — chính xác tuyệt đối
          2. cột sha256 — chọn file có SHA khớp trong số file cùng (lớp, tên)
          3. chỉ (lớp, tên): nếu một (lớp, tên) có nhiều file (vd. trùng tên giữa train/ và test/ gốc)
             mà manifest không chứa đủ mọi bản → KHÔNG đoán, raise. Lý do: PD-fit và PD-test có thể
             trỏ vào cùng một file = rò rỉ. Người A chạy notebooks/09_resolve_pd_paths.py để thêm rel_path.
        """
        import hashlib
        has_rel = "rel_path" in df.columns
        has_sha = "sha256" in df.columns
        key_count = collections.Counter(zip(df["pd_class"].astype(str), df["image_id"].astype(str)))
        used = collections.Counter()
        paths, missing, ambiguous, sha_bad = [], [], [], []
        for i, (cls, name) in enumerate(zip(df["pd_class"].astype(str), df["image_id"].astype(str))):
            if has_rel and pd.notna(df["rel_path"].iloc[i]) and str(df["rel_path"].iloc[i]):
                p = self.root / str(df["rel_path"].iloc[i])
                paths.append(p if p.exists() else None)
                if not p.exists():
                    missing.append(str(df["rel_path"].iloc[i]))
                continue
            cands = self.index.get((cls, name), [])
            if not cands:
                paths.append(None)
                missing.append(f"{cls}/{name}")
                continue
            if has_sha:
                want = str(df["sha256"].iloc[i])
                hit = [c for c in cands if hashlib.sha256(c.read_bytes()).hexdigest() == want]
                if hit:
                    paths.append(hit[0])
                else:
                    paths.append(None)
                    sha_bad.append(f"{cls}/{name}")
                continue
            if len(cands) > key_count[(cls, name)]:
                ambiguous.append(f"{cls}/{name} ({len(cands)} file)")
                paths.append(None)
                continue
            paths.append(cands[used[(cls, name)]])
            used[(cls, name)] += 1
        if missing:
            raise FileNotFoundError(
                f"{len(missing)}/{len(df)} ảnh PD không tìm thấy dưới {self.root} "
                f"(ví dụ: {missing[:3]}). Lớp tìm thấy trong thư mục: {self.classes[:6]}... "
                "→ kiểm tra --pd-root có đúng bản PlantDoc classification không."
            )
        if sha_bad:
            raise ValueError(f"{len(sha_bad)} ảnh có SHA256 không khớp manifest (ví dụ {sha_bad[:3]}) "
                             "→ dataset PD khác bản đã đóng băng.")
        if ambiguous:
            raise ValueError(
                f"{len(ambiguous)} dòng manifest mơ hồ: cùng (lớp, tên file) nhưng có nhiều file dưới pd_root "
                f"(ví dụ {ambiguous[:3]}). Không thể biết ảnh nào thuộc split này → có nguy cơ rò rỉ giữa "
                "PD-fit/PD-val và PD-test. Người A chạy notebooks/09_resolve_pd_paths.py để sinh manifest có "
                "cột rel_path, rồi dùng file đó thay cho pd_pool_split.csv."
            )
        return paths


_PD_INDEX_CACHE: dict = {}


def get_pd_index(root) -> PDImageIndex:
    key = str(Path(root).resolve())
    if key not in _PD_INDEX_CACHE:
        _PD_INDEX_CACHE[key] = PDImageIndex(root)
    return _PD_INDEX_CACHE[key]


class PDDataset(Dataset):
    """
    PlantDoc dataset từ manifest (đã qua load_pd_manifest). Trả (img, label, image_id).
    label_col: 'pd_label' (27 lớp PD, mặc định) hoặc 'pv_label'.
    """
    def __init__(self, df: pd.DataFrame, pd_root, transform=None, label_col: str = "pd_label"):
        self.df = df.reset_index(drop=True)
        self.paths = get_pd_index(pd_root).resolve_df(self.df)
        self.labels = self.df[label_col].astype(int).to_numpy()
        self.ids = self.df["image_id"].astype(str).tolist()
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, int(self.labels[idx]), self.ids[idx]


def find_pd_root(base="/kaggle/input", max_depth: int = 6) -> Path | None:
    """
    Tìm thư mục PlantDoc classification dưới base mà KHÔNG quét toàn bộ file (chỉ đi theo thư mục,
    bỏ qua cây PlantVillage). Thư mục hợp lệ: chứa >= 20 lớp PD, trực tiếp hoặc qua train/ test/.
    """
    pd_set = set(PD_CLASSES)
    skip = {"color", "grayscale", "segmented"}
    base = Path(base)
    stack = [(base, 0)]
    while stack:
        d, depth = stack.pop()
        try:
            subdirs = [e for e in os.scandir(d) if e.is_dir()]
        except (PermissionError, FileNotFoundError):
            continue
        names = {e.name for e in subdirs}
        hit = len(names & pd_set)
        for sub in ("train", "test"):
            if sub in names:
                try:
                    hit = max(hit, len({e.name for e in os.scandir(Path(d) / sub) if e.is_dir()} & pd_set))
                except OSError:
                    pass
        if hit >= 20:
            return Path(d)
        if depth < max_depth:
            for e in subdirs:
                if e.name not in skip and e.name not in pd_set:
                    stack.append((Path(e.path), depth + 1))
    return None


class FeatureDataset(Dataset):
    def __init__(self, features_npy, labels_npy):
        self.features = np.load(features_npy, mmap_mode="r")
        self.labels = np.load(labels_npy)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return torch.from_numpy(np.array(self.features[idx])), int(self.labels[idx])
