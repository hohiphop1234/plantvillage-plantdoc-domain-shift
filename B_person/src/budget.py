"""
src/budget.py — lấy mẫu budget nhãn PD-fit, LỒNG NHAU thật sự (PLAN §6)

Thang budget {0, 27, 54, 108, 216, 432, 864, all} = 1, 2, 4, 8, 16, 32 ảnh/lớp, rồi toàn bộ PD-fit.

Mỗi (seed, resample):
  - mỗi lớp có MỘT hoán vị ngẫu nhiên cố định; tập của budget b = tiền tố alloc_c(b) của hoán vị lớp c
    → S27 ⊂ S54 ⊂ ... được bảo đảm bằng cấu trúc (bản cũ hoán vị lại ở mỗi budget nên KHÔNG lồng nhau).
  - alloc(b) được tăng dần từ alloc của budget trước, từng ảnh một, ưu tiên lớp thiếu nhiều nhất so với
    mục tiêu T_c(b) theo luật PLAN §6: chia đều floor(b/K), lớp nhỏ cạn ảnh thì lấy hết, phần dư phân bổ
    theo tỉ lệ số ảnh còn lại của các lớp. Vì chỉ cộng thêm, tính lồng nhau luôn đúng; tổng luôn = b.
  - sàn >= 1 ảnh/lớp khi b >= K.
"""
from __future__ import annotations

import numpy as np

BUDGETS = [0, 27, 54, 108, 216, 432, 864, -1]   # -1 = all


def _target(n_c: np.ndarray, b: int) -> np.ndarray:
    K = len(n_c)
    alloc = np.minimum(b // K, n_c).astype(float)
    rem = b - alloc.sum()
    cap = n_c - alloc
    if rem > 0 and cap.sum() > 0:
        alloc += np.minimum(cap, rem * cap / cap.sum())
    return alloc


def nested_allocations(labels: np.ndarray, budgets: list[int], rng: np.random.RandomState):
    """
    Trả về (classes, {budget: index array vào labels}, {budget: số ảnh/lớp}).
    budget -1 hoặc >= len(labels) → toàn bộ.
    """
    labels = np.asarray(labels)
    classes, n_c = np.unique(labels, return_counts=True)
    K = len(classes)
    perms = [rng.permutation(np.where(labels == c)[0]) for c in classes]
    tie = rng.permutation(K)                     # thứ tự phá hòa, cố định trong (seed, resample)
    alloc = np.zeros(K, dtype=int)
    out_idx, out_cnt = {}, {}
    for b in sorted(budgets, key=lambda x: (x < 0, x)):
        bb = len(labels) if (b < 0 or b >= len(labels)) else b
        if bb < alloc.sum():
            raise ValueError("budget phải tăng dần")
        T = _target(n_c, bb)
        while alloc.sum() < bb:
            ok = alloc < n_c
            deficit = np.where(ok, T - alloc, -np.inf)
            best = np.flatnonzero(deficit == deficit.max())
            c = best[np.argmin(tie[best])]
            alloc[c] += 1
        idx = np.concatenate([perms[c][:alloc[c]] for c in range(K)]) if bb > 0 else np.array([], dtype=int)
        out_idx[b] = np.sort(idx).astype(int)
        out_cnt[b] = alloc.copy()
    return classes, out_idx, out_cnt
