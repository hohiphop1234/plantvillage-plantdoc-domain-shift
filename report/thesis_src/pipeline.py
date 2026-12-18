import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

fig, ax = plt.subplots(figsize=(11, 6.2))
ax.set_xlim(0, 110); ax.set_ylim(0, 62); ax.axis("off")
plt.rcParams["font.family"] = "DejaVu Sans"

def box(x, y, w, h, text, fc="#eef2f7", ec="#4c72b0", bold=False, fs=7.9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", wrap=True)

def arrow(x1, y1, x2, y2, c="#555"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=c, lw=1.2))

# Phase 0
ax.text(1, 59, "Phase 0 — Dữ liệu & protocol (Người A)", fontsize=10, fontweight="bold", color="#333")
box(1, 46, 20, 10, "PlantVillage color\n54,305 ảnh · 38 lớp")
box(1, 32, 20, 10, "PlantDoc classification\n2,922 ảnh · 28 lớp")
box(26, 39, 20, 17, "Class mapping v2\n27 PV ↔ 27 PD\n21 exact · 6 approx\nkappa 0.971")
box(51, 46, 21, 10, "pv_split v3 (group + stratify)\n26,318 / 5,267 / 5,260")
box(51, 30, 21, 13, "PD split (stratified)\nPD-fit 1,489 · PD-val 263\nPD-test 1,168 (đóng băng,\nSHA256)", fc="#fdecea", ec="#c44e52")
arrow(21, 51, 26, 49); arrow(21, 37, 26, 45); arrow(46, 50, 51, 51); arrow(46, 43, 51, 38)

# Experiments
ax.text(1, 25, "Thực nghiệm (PV-val / PD-val để chọn mô hình)", fontsize=10, fontweight="bold", color="#333")
box(1, 10, 22, 12, "Stage A: 4 strategy × seed 0\nS0 · S1 · S2 CutMix · S3\n→ survivors S1, S3")
box(27, 10, 22, 12, "Stage B: S0, S1, S3 × seed 1, 2\n9 checkpoint ResNet-18\nchọn theo PV-val")
box(53, 10, 25, 12, "Stage E/E+ & D\nfeature CNN · CNN+BN · DINOv2\nlinear probe 8 budget × 30\nfull FT 6 budget × 3 seed")
arrow(23, 16, 27, 16); arrow(49, 16, 53, 16); arrow(61, 30, 61, 22, c="#4c72b0"); ax.text(62, 26, "chỉ PD-fit / PD-val", fontsize=7.5, color="#4c72b0")

# PD-test unlock
box(84, 30, 24, 26, "A1 — unlock PD-test\n(chỉ Người A, 1 lần chạy,\n6 lần unlock, có log)\n\nRQ1 domain gap\nRQ2 Δ + CI + McNemar\nRQ3 learning curve", fc="#fdecea", ec="#c44e52", bold=False)
box(84, 6, 24, 18, "B4 — hình & bảng (CPU)\nC1 — sanity check PD-val\nlatency CPU (RQ4)")
arrow(78, 18, 84, 38); arrow(72, 36, 84, 40, c="#c44e52"); arrow(96, 30, 96, 24)
fig.savefig("fig_pipeline.png", dpi=220, bbox_inches="tight")
print("ok")
