# B_person — Training & Benchmark (Người B)

> Vai trò: **Training & Benchmark** — sở hữu `train script, config, logger, latency bench`.
> Chạy mọi thứ trên **PV-val / PD-val**, KHÔNG chạm PD-test (chỉ Người A được chạm — PLAN_v4 §5/§11).
> Tương thích độc lập với Người A sau khi `pv_split.csv` v2 + `pd_*_manifest` đã đóng băng.

## Cấu trúc thư mục

```
B_person/
  README.md              # file này
  requirements.txt
  configs/
    S0_baseline.yaml     # S0: minimal aug, PLAN §5
    S1_basic_aug.yaml    # S1: flip, rotation, RRC, light jitter
    S2_cutmix.yaml       # S2: CutMix α=0.2
    S3_field_aug.yaml    # S3: blur, erasing, perspective, strong jitter
  src/
    __init__.py
    utils.py             # seed_everything, config_hash, GPUHourLogger, metrics
    datasets.py          # PV/PD dataset, load_pv_split, 24 mapped classes
    transforms.py        # S0–S3 train transforms + eval + DINOv2/CLIP transforms
    models.py            # ResNet-18 / EfficientNet-B0 / MobileNetV3-Small + DINOv2/CLIP extractors
    engine.py            # train_loop, train_one_epoch, validate (AMP, channels_last, early stop)
  scripts/
    smoke_test.py        # 1 epoch, 5% data — chạy trước 27/09
    train_source.py      # Stage A/B/C: 1 config × 1 seed → checkpoint + results + predictions parquet
    extract_features.py  # Stage E/E+: forward 1 lần → .npy float16 (CNN + DINOv2/CLIP)
    bn_adapt.py          # Stage E+: BN-stats adaptation, zero labels
    probe_curve.py       # CPU: 240 fits logistic regression → budget_curve.csv
    bench_latency.py     # CPU batch=1, 50 warmup + 300 measured × 3, median±MAD + p95
    make_figures.py      # Figure 1–3 từ cache (zero GPU)
    run_all.sh           # orchestrate toàn bộ pipeline (uncomment từng stage khi sẵn sàng)
```

## Cài đặt (Kaggle đã có torch/torchvision)

```bash
pip install -r requirements.txt
# scikit-learn, pandas, pyyaml, tqdm, matplotlib, seaborn, pyarrow (optional)
```

## Checklist Phase 0 (trước 27/09)

- [ ] `analysis_plan.md` đã ký — khóa scope (sau 27/09 chỉ cắt, không thêm)
- [ ] `smoke_test.py` **PASS** trên pv_split.csv v2 (5% data, 1 epoch, val macro-F1 > 0)
- [ ] `extract_features.py` chạy được nhánh DINOv2/CLIP (Stage E+ bắt buộc cho paper, PLAN §2)
- [ ] `bench_latency.py` chạy thử trên 1 model pretrained → ra median±MAD, p95
- [ ] Venue + template paper đã tải; draft paper đã mở khung

## Chạy nhanh

```bash
# Smoke test (Phase 0, trên Kaggle)
python scripts/smoke_test.py \
  --pv-root /kaggle/input/plantvillage-dataset/color \
  --pv-split /kaggle/input/pv-split-v2/pv_split.csv \
  --class-mapping /kaggle/input/class_mapping.csv

# Stage A — 4 run screening seed 0 (27/09 – 03/10)
for cfg in configs/S0_baseline.yaml configs/S1_basic_aug.yaml \
           configs/S2_cutmix.yaml configs/S3_field_aug.yaml; do
  python scripts/train_source.py --config "$cfg" --seed 0
done

# Stage B — baseline + survivor × seed 1,2 (04–11/10, uncomment trong run_all.sh)
# Stage D — full fine-tune 6 budgets × 3 seeds
# Stage E — extract_features → probe_curve (CPU, 240 fits)
# Stage E+ — DINOv2 probe + BN adaptation
# Bench latency × 3 repeats
# Figures 1–3
```

## Quy tắc quan trọng

1. **Config hash:** `sha1(yaml_sorted)[:8]` → ghi vào `results.csv` + prediction filename để trace
2. **Seeds:** `{0,1,2}` cùng list mọi strategy (paired comparison). Gọi `seed_everything(seed)` mỗi run.
3. **Metric chính: macro-F1** (PLAN §9). Early stopping + model selection trên PV-val macro-F1.
4. **Không chạm PD-test:** mọi script eval trên PV-val hoặc PD-val. PD-test predictions chỉ A đọc.
5. **Preprocessing DINOv2 ≠ ResNet** — transforms.py đã tách riêng (DINOV2_EVAL_TRANSFORM, CLIP_EVAL_TRANSFORM). Kiểm lại mean/std khi thêm extractor mới.

## Timeline tương ứng PLAN_v4 §10

| Thời gian | Việc của B |
|---|---|
| 19–26/09 | smoke_test ✅, dựng train script, bench_latency, extract_features DINOv2-ready |
| 27/09–03/10 | **Stage A**: 4 run screening (S0–S3, seed 0) → chọn ≤2 survivor |
| 04–11/10 | **Stage B**: 6 run confirmation (baseline + survivor × seed 1,2) → gửi checkpoint cho A eval PD-test |
| 12–19/10 | **Stage D+E+E+**: extract features, BN adapt, 240 fits probe curve, full FT 18 runs |
| **19/10** | **GPU FREEZE** — không train gì nữa cho paper |
| 20/10–02/11 | make_figures, phân tích từ cache |
