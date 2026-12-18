"""English versions of the figures (from results_b4/tables) + English pipeline diagram."""
import csv, pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = pathlib.Path(__file__).parent
TAB = HERE.parent.parent / "results_b4" / "tables"
rd = lambda f: list(csv.DictReader(open(TAB / f, encoding="utf-8")))
plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": .3})
LBL = {"S0_baseline": "S0 baseline", "S1_basic_aug": "S1 basic aug", "S3_field_aug": "S3 field aug", "BNadapt-S0_baseline": "S0 + BN-adapt"}

# Figure 1 — domain gap
t1 = rd("table1_domain_gap.csv"); pv_sd = {"S0_baseline": .00118, "S1_basic_aug": .00095, "S3_field_aug": .00032}
x = np.arange(len(t1)); w = .38
fig, ax = plt.subplots(figsize=(7, 4.2))
# full-precision values from A1 stats/rq1_domain_gap.csv (CSV in results_b4 is rounded to 4 d.p.)
PV = {"S0_baseline": 0.9961, "S1_basic_aug": 0.995467, "S3_field_aug": 0.996667}
PDX = {"S0_baseline": 0.133493, "S1_basic_aug": 0.189554, "S3_field_aug": 0.209136, "BNadapt-S0_baseline": 0.179546}
pv = [PV.get(r["experiment"], 0) for r in t1]
pdm = np.array([PDX[r["experiment"]] for r in t1])
err = np.vstack([pdm - [float(r["pd_test_f1_exact_ci_lo"]) for r in t1], [float(r["pd_test_f1_exact_ci_hi"]) for r in t1] - pdm])
ax.bar(x - w/2, pv, w, yerr=[pv_sd.get(r["experiment"], 0) for r in t1], capsize=3, color="#4c72b0", label="PV-val (source)")
ax.bar(x + w/2, pdm, w, yerr=err, capsize=3, color="#dd8452", label="PD-test (target, exact subset, 95% CI)")
for i, (a, b) in enumerate(zip(pv, pdm)):
    if a: ax.text(i - w/2, a + .01, f"{a:.3f}", ha="center", fontsize=8)
    ax.text(i + w/2, b + .03, f"{b:.3f}", ha="center", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels([LBL[r["experiment"]] for r in t1]); ax.set_ylim(0, 1.22); ax.set_ylabel("macro-F1")
ax.legend(loc="upper center", ncol=2, fontsize=8, frameon=False); fig.tight_layout(); fig.savefig(HERE / "en_fig1.png", dpi=300); plt.close(fig)

# Figure 2 — label-budget curve
t2 = rd("table2_budget_curve.csv")
fig, ax = plt.subplots(figsize=(7.2, 4.6))
style = {"probe_cnn": ("#1f77b4", "Linear probe · ResNet-18 (PV)"), "probe_cnn_bn": ("#9467bd", "Linear probe · ResNet-18 + BN-adapt"),
         "probe_dinov2": ("#2ca02c", "Linear probe · DINOv2 ViT-S/14 (frozen)")}
for k, (c, lab) in style.items():
    rows = [r for r in t2 if r["path"] == k]
    n = np.array([max(1, int(r["n_labels"])) for r in rows]); m = np.array([float(r["macro_f1_mean"]) for r in rows])
    lo = np.array([float(r["lo95"]) for r in rows]); hi = np.array([float(r["hi95"]) for r in rows])
    ax.plot(n, m, marker="o", ms=4, color=c, label=lab); ax.fill_between(n, lo, hi, color=c, alpha=.18)
rows = [r for r in t2 if r["path"] == "full_ft"]
ax.errorbar([int(r["n_labels"]) for r in rows], [float(r["macro_f1_mean"]) for r in rows], yerr=[float(r["sd"]) for r in rows],
            marker="s", ms=5, capsize=3, color="#ff7f0e", label="Full fine-tune · ResNet-18 (3 seeds, ±1 SD)")
ax.set_xscale("log"); ax.set_xlabel("Number of labelled PlantDoc images (log; 1 = zero-label)"); ax.set_ylabel("macro-F1 (PD-test, 27 classes)")
ax.legend(fontsize=8, loc="upper left"); fig.tight_layout(); fig.savefig(HERE / "en_fig2.png", dpi=300); plt.close(fig)

# Figure 4 (RQ2 deltas)
t4 = rd("table4_rq2.csv"); order = ["BNadapt-S0_baseline", "S1_basic_aug", "S3_field_aug"]
t4 = sorted(t4, key=lambda r: order.index(r["experiment"]))
fig, ax = plt.subplots(figsize=(7.6, 3.0)); y = np.arange(len(t4))[::-1]
dm = np.array([float(r["delta_mean"]) for r in t4]); lo = np.array([float(r["ci_lo"]) for r in t4]); hi = np.array([float(r["ci_hi"]) for r in t4])
seeds = [[float(s) for s in r["delta_per_seed"].split()] for r in t4]
xt = max(hi.max(), max(max(s) for s in seeds)) + .008
ax.errorbar(dm, y, xerr=[dm - lo, hi - dm], fmt="o", capsize=4, color="#333")
for yi, s, r in zip(y, seeds, t4):
    ax.scatter(s, [yi] * len(s), marker="|", s=120, color="#c44e52", zorder=3)
    ax.text(xt, yi, r["verdict"].split(" (")[0], va="center", fontsize=8)
ax.axvline(0, color="k", lw=.8, ls="--"); ax.set_yticks(y); ax.set_yticklabels([LBL[r["experiment"]] for r in t4])
ax.set_xlim(-.01, xt + .085); ax.set_xlabel("Δ macro-F1 vs S0 baseline (PD-test, exact subset)")
fig.tight_layout(); fig.savefig(HERE / "en_fig4.png", dpi=300); plt.close(fig)

# Pipeline diagram (English)
fig, ax = plt.subplots(figsize=(11, 6.2)); ax.set_xlim(0, 110); ax.set_ylim(0, 62); ax.axis("off")
def box(x, y, w, h, text, fc="#eef2f7", ec="#4c72b0"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.9)
def arrow(x1, y1, x2, y2, c="#555"): ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=c, lw=1.2))
ax.text(1, 59, "Phase 0 — Data & protocol (Member A)", fontsize=10, fontweight="bold", color="#333")
box(1, 46, 20, 10, "PlantVillage (color)\n54,305 images · 38 classes"); box(1, 32, 20, 10, "PlantDoc (classification)\n2,922 images · 28 classes")
box(26, 39, 20, 17, "Class mapping v2\n27 PV ↔ 27 PD\n21 exact · 6 approx\nkappa 0.971")
box(51, 46, 23, 10, "pv_split v3\n(grouped + stratified)\n26,318 / 5,267 / 5,260")
box(51, 30, 21, 13, "PD split (stratified)\nPD-fit 1,489 · PD-val 263\nPD-test 1,168 (frozen,\nSHA-256)", fc="#fdecea", ec="#c44e52")
arrow(21, 51, 26, 49); arrow(21, 37, 26, 45); arrow(46, 50, 51, 51); arrow(46, 43, 51, 38)
ax.text(1, 25, "Experiments (model selection on PV-val / PD-val only)", fontsize=10, fontweight="bold", color="#333")
box(1, 10, 22, 12, "Stage A: 4 strategies × seed 0\nS0 · S1 · S2 CutMix · S3\n→ survivors S1, S3")
box(27, 10, 22, 12, "Stage B: S0, S1, S3 × seeds 1, 2\n9 ResNet-18 checkpoints\nselected on PV-val")
box(53, 10, 25, 12, "Stages E/E+ & D\nCNN · CNN+BN · DINOv2 features\nlinear probe 8 budgets × 30\nfull FT 6 budgets × 3 seeds")
arrow(23, 16, 27, 16); arrow(49, 16, 53, 16); arrow(61, 30, 61, 22, c="#4c72b0"); ax.text(62, 26, "PD-fit / PD-val only", fontsize=7.5, color="#4c72b0")
box(84, 30, 24, 26, "A1 — PD-test unlock\n(Member A only, one run,\n6 logged unlocks)\n\nRQ1 domain gap\nRQ2 Δ + CI + McNemar\nRQ3 learning curves", fc="#fdecea", ec="#c44e52")
box(84, 6, 24, 18, "B4 — figures & tables (CPU)\nC1 — PD-val sanity check\nCPU latency (RQ4)")
arrow(78, 18, 84, 38); arrow(72, 36, 84, 40, c="#c44e52"); arrow(96, 30, 96, 24)
fig.savefig(HERE / "en_fig_pipeline.png", dpi=220, bbox_inches="tight"); plt.close(fig)
from PIL import Image
print({f: Image.open(HERE / f).size for f in ["en_fig1.png", "en_fig2.png", "en_fig4.png", "en_fig_pipeline.png"]})
