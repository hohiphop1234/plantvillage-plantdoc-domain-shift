# Analysis plan — Phương pháp thống kê và đánh giá (precommit)

**Phiên bản:** v4.2 (khóa scope 27/09/2026, aligned với PLAN_v4.md)  
**Deadline ký:** 26/09/2026 — sau mốc này chỉ được cắt, không được thêm (PLAN §10)  
**Người ký:** Người A (Data & Protocol) · Người B (Training & Benchmark)  
**Protocol cố định:** PV (source, laboratory-like) → PD (target, field proxy) · 24 lớp mapped (15 exact + 9 approx, 14 excluded) · 29,807 ảnh PV sau khi loại 8 byte-identical

---

## 0. Scope & dữ liệu đã đóng băng (Phase 0 ✅)

| Artifact | Giá trị | SHA / nguồn |
|---|---|---|
| `pv_split.csv` v2 | 29,807 ảnh, 24 lớp, `StratifiedGroupKFold` trên `leaf_key` + loại 8 byte-identical | `9e07a494f6654cee7456286e000b44cbe12d99edce680104faa2caef73143e0d` — Kaggle slug `votru/pv-split-v2` |
| `pd_test_manifest.csv` | 1,168 ảnh (40% PD) — **đóng băng, không đụng** | `897f21bbdd70079365c2cdbf485f480527b1e262e2fe7ace7125c02b7d99d028` |
| `pd_pool_split.csv` | 1,752 ảnh: `PD-val` 263 + `PD-fit` 1,489 | `f6c0e6bf...` |
| `class_mapping.csv` | 15 exact + 9 approx + 14 excluded, raw agreement đã ghi | 2 reviewer độc lập, luật bảo thủ §4 PLAN |
| `pv_duplicate_report.csv` | 8 ảnh byte-identical đã loại (Tomato___Late_blight) | — |
| Label space báo cáo | 27 lớp PD (loại `Tomato_two_spotted_spider_mites_leaf`, n=2) | 2,920 ảnh |

- PD đã gộp `train/` + `test/` gốc rồi split lại stratified; không dùng split gốc.
- PV `leaf_key` chỉ phủ 3.6% (1,950/54,305), 665 group >1 ảnh, max 6 ảnh/group — vẫn dùng `StratifiedGroupKFold` (chi phí 0) nhưng **không claim "group-aware protocol"**, chỉ ghi limitation đã đo (§4 PLAN).
- Preprocessing: resize 256 → crop 224 (random train / center eval), ImageNet mean/std. Val/test không augment.
- Backbone chính: **ResNet-18 ImageNet-pretrained** (`IMAGENET1K_V1`). E+ thêm **DINOv2 ViT-S/14** (fallback CLIP ViT-B/32) frozen làm feature extractor.

---

## 1. Metric chính & nguyên tắc thống kê chung

- **Primary metric: macro-F1** (PD mất cân bằng, PLAN §9). Kèm accuracy, balanced accuracy, per-class F1, confusion matrix normalized.
- **Seeds:** `{0, 1, 2}` — dùng **cùng list** cho mọi strategy (paired comparison, giảm variance). Seed ảnh hưởng qua khởi tạo head, thứ tự batch và budget resampling; backbone pretrained cố định.
- **Bootstrap:** 2,000 resamples cho 95% CI (thống nhất với PLAN §7; đủ cho CI 95%). 10,000 chỉ dùng nếu cần kiểm tra lại, không đổi kết luận.
- **Quy tắc "consistent" (precommit, PLAN §9):** Δ được xem là *consistent* chỉ khi **95% paired-bootstrap CI của Δ không chứa 0 VÀ dấu Δ giống nhau ở cả 3 seed**. Nếu không đạt → viết *"no consistent improvement observed"*, không viết *"X tốt hơn Y"*.
- **Báo cáo tách hai nguồn bất định:** (a) seed variance (mean ± std trên 3 seed) và (b) test sampling (bootstrap CI trên predictions). Ghi rõ 3 seeds là **mức tối thiểu — limitation về statistical power**.
- **Reference range để phát hiện lỗi pipeline** (không phải tiêu chí đúng/sai): PV in-domain 0.95–0.99, PD zero-shot 0.20–0.50, PD sau adaptation 0.40–0.65. Ngoài khoảng → kiểm tra split/mapping/preprocessing, không tự động coi là sai.

---

## 2. RQ1 — Độ suy giảm PV → PD và vị trí lỗi

**Câu hỏi:** Hiệu năng suy giảm bao nhiêu khi zero-shot PV→PD, lỗi tập trung ở đâu?

**Trả lời bởi:** Stage B (confirmation) — checkpoint được chọn trên **PV-val** (zero target labels).

- **So sánh:** PV-val macro-F1 (in-domain) vs PD-test macro-F1 (cross-domain) trên cùng checkpoint `PV-val macro-F1 cao nhất` mỗi seed.
- **Thống kê:**
  - Bootstrap 95% CI cho macro-F1 trên PV-val và PD-test (2,000 resamples, lấy từ `predictions/*.parquet`).
  - Paired bootstrap 95% CI cho Δ = PD-test − PV-val (nếu so cùng model).
  - Per-class F1 + confusion matrix normalized để xác định lớp/kiểu confusion chịu gap.
- **Báo cáo:** Figure 1 — domain-gap bar chart (PV in-domain vs PD zero-shot) với CI.

> Không dùng PV-val vs PD-test như paired McNemar trên cùng tập ảnh (hai tập khác nhau). McNemar chỉ dùng cho so sánh hai strategy trên **cùng PD-test** ở RQ2.

---

## 3. RQ2 — Augmentation không dùng nhãn target cải thiện được bao nhiêu?

**Trả lời bởi:** Stage A (screening) + Stage B (confirmation).

### Stage A — screening (seed 0, ResNet-18, chỉ trên PV-val)

| ID | Strategy | Nội dung (chốt trước) |
|---|---|---|
| S0 | baseline | không augment ngoài crop/flip tối thiểu |
| S1 | basic aug | flip, rotation ±20°, RandomResizedCrop(0.7–1.0), color jitter nhẹ |
| S2 | CutMix | α = 0.2 |
| S3 | field-oriented aug | Gaussian blur, random erasing, perspective, strong color jitter |

- **Luật loại (precommit):** strategy nào có **PV-val macro-F1 thấp hơn baseline > 2 điểm** → loại (dấu hiệu aug phá source fitting). Giữ **tối đa 2 survivor**.
- Không chạm PD-test/PD-val ở Stage A.

### Stage B — confirmation (3 seeds cho baseline + survivor, tối đa 3 config)

- Mỗi config đánh giá trên **PD-test đúng một lần duy nhất**. Tổng số lần unlock PD-test cho RQ1+RQ2 = **≤3**.
- "Model tốt nhất" = checkpoint có **PV-val macro-F1 cao nhất** (không phải PD-test cao nhất).
- **Thống kê trên PD-test (lấy từ cache):**
  - Paired bootstrap 95% CI cho Δ macro-F1 giữa mỗi survivor vs baseline (trên cùng ảnh PD-test, cùng seed).
  - McNemar test cho paired predictions trên cùng PD-test (bổ trợ, không thay bootstrap CI).
  - Áp quy tắc *consistent* ở §1 để kết luận.
- **Kết quả hợp lệ ngay cả khi Δ≈0:** khi đó claim chính chuyển sang *"augmentation không đủ, nhãn target là điều kiện cần"* (§3 PLAN).

### Claim phụ 2 — Source-domain validation là proxy yếu

- Tính **Kendall tau** giữa thứ hạng strategy trên **PV-val** và trên **PD-test** (lấy từ predictions đã lưu, zero GPU). Đây là contribution phương pháp luận rẻ nhất; báo cáo kèm scatter Figure 3.

---

## 4. RQ3 — Cần bao nhiêu ảnh target có nh��n?

**Trả lời bởi:** Stage D + E + **E+** (E+ là bắt buộc cho paper, ~0.6 GPU-h, ride trên feature cache).

### 4.1 Cache feature (đòn tối ưu chính)

```
Với mỗi checkpoint PV: forward MỘT LẦN qua PD-fit / PD-val / PD-test
  → lưu penultimate features (.npy, float16) + logits
Learning curve = logistic regression trên features đã cache (CPU, vài giây/fit)
```

- `extract_features.py` phải có sẵn nhánh **DINOv2/CLIP** từ Phase 0; preprocessing theo đúng spec từng model (DINOv2 ≠ ResNet — lỗi im lặng phổ biến).
- Mọi phân tích sau đó (confusion, bootstrap, McNemar, Kendall tau, Grad-CAM candidate) đều lấy từ cache — **zero GPU**.

### 4.2 Budget — 8 mức lồng nhau (đã hiệu chỉnh theo PD-fit = 1,489)

```
{0, 27, 54, 108, 216, 432, 864, all}
 │   │                          └─ 58% của all
 │   └─ 1 ảnh/lớp (27 lớp)
 └─ zero-shot / zero-label
```

- Diễn giải: **1, 2, 4, 8, 16, 32 ảnh/lớp, rồi all** — mỗi nấc là một mức annotation cost có thật.
- **Lồng nhau:** `S27 ⊂ S54 ⊂ S108 ⊂ ...` để curve đọc được và giảm variance.
- **Stratified, sàn ≥1 ảnh/lớp.** Từ mức 432 trở lên, lớp nhỏ cạn ảnh → sampler chuyển sang *lấy hết lớp nhỏ + phân bổ phần dư theo tỉ lệ*. Ghi số ảnh/lớp thực tế mỗi mức vào `budget_manifest.csv` (để caption trung thực). `all` = toàn bộ PD-fit (1,489), **không** phải một mức stratified.
- **PD-val (263 ảnh)** chỉ dùng để chọn biến thể (linear probe vs full FT) ở **từng budget**; số nhãn của PD-val phải được cộng vào annotation cost khi báo cáo (train+val).

### 4.3 Ba đường trên cùng một hình (Figure 2 — money figure)

| Đường | Nguồn | Chi phí | Đọc được gì |
|---|---|---|---|
| Linear probe trên CNN feature | Stage E, CPU | ~0.2 GPU-h + 240 fits | ngưỡng khi đóng băng backbone |
| Full fine-tune | Stage D, GPU: 6 budget × 3 seed = 18 runs, mỗi run ~2–3 phút | ~0.9 GPU-h | điểm giao với linear probe = khuyến nghị triển khai |
| **Foundation probe (DINOv2/CLIP frozen)** | Stage E+, forward một lần + logistic regression cùng hyperparam/budget | ~0.4 GPU-h, **zero fine-tuning** | feature tốt hơn dịch cả đường cong lên bao nhiêu |

- Cả ba chạy trên **cùng 8 budget lồng nhau**, cùng 10 lần resample ngẫu nhiên × 3 seed = **240 fits**, shaded 95% CI.
- Hai điểm giao đều là finding: linear probe × full FT và khoảng cách foundation vs CNN cho biết *chọn feature tốt hơn có đáng giá hơn mọi adaptation trick hay không*.

### 4.4 Hai baseline zero-label (không dùng nhãn target)

| Baseline | Cách làm | Xếp vào |
|---|---|---|
| **BN-stats adaptation** | recompute BatchNorm running stats trên ảnh **PD-fit không nhãn**, không backprop (~0.2 GPU-h) | RQ2 (cạnh augmentation), **không** tính annotation cost |
| **Foundation probe zero-shot** (budget 0) | điểm đầu của đường foundation trên Figure 2 | RQ3 baseline |

- BN adaptation báo cáo số ảnh không nhãn đã dùng + số lần forward; nếu probe foundation áp đảo mọi strategy → đó là **finding mạnh**, đổi framing paper thành *"feature tốt hơn quan trọng hơn adaptation trick"*.

### 4.5 Deliverable RQ3

- Hình `macro-F1 vs #target labels` với shaded 95% CI, 3 đường.
- Bảng *"số nhãn tối thiểu để đạt +5 / +10 / +15 điểm macro-F1 so với zero-shot"*, một cột mỗi đường.

---

## 5. Phân tích phụ — lấy từ `predictions/*.parquet` (zero GPU)

Mỗi lần eval lưu `predictions/{config_hash}_{seed}_{split}.parquet` gồm `image_id, y_true, y_pred, logits`.

Từ đó, không cần GPU (PLAN §7):

- confusion matrix (normalized) — Figure 4
- per-class F1 (xác định lớp ch��u gap)
- bootstrap 95% CI (2,000 resamples)
- paired bootstrap cho Δ giữa 2 strategy
- McNemar test trên cùng tập ảnh
- Kendall tau: PV-val ranking vs PD-test ranking — Figure 3
- calibration / ECE + reliability diagram (phân tích phụ, không phải RQ)
- chọn ảnh cho Grad-CAM (chỉ luận văn): lấy case sai với confidence cao nhất

> Nhờ cache, Grad-CAM và error analysis trở thành extension **zero-GPU** — chắc chắn làm được, không phải "nếu còn thời gian".

---

## 6. Test-set discipline (PLAN §5)

1. **PD-test đóng băng từ Phase 0**, có manifest + SHA256. Không dùng split gốc của PlantDoc.
2. Mọi quyết định strategy/hyperparameter/checkpoint cho **RQ2 chỉ dựa PV-val**. **PD-val chỉ dùng cho RQ3** (và phải cộng nhãn vào cost). Nếu chọn theo PD-val cho RQ2 thì setting không còn là zero-label.
3. "Model tốt nhất" = checkpoint có **PV-val macro-F1** cao nhất, seed protocol cố định. Không phải model có PD-test cao nhất.
4. Mỗi lần eval PD-test ghi vào `test_unlock_log.md` (ngày, config hash, lý do). Luận văn báo cáo **tổng số lần unlock** (mục tiêu paper: ≤3).
5. **Chỉ Người A được chạy eval trên PD-test** (Người B chạy mọi thứ trên PV-val/PD-val). Tách quyền để biến luật khóa test set thành ràng buộc thực tế.
6. Vi phạm (dùng PD-test để tune) → ghi nhận trong Limitations, không giấu.

---

## 7. Reproducibility & Cost accounting

**Reproducibility:**

- Seeds `{0, 1, 2}` cho `torch`, `numpy`, `random`, `torch.cuda.manual_seed_all`; `cudnn.deterministic=True` (ghi rõ trade-off tốc độ).
- Config: một YAML mỗi run, hash đưa vào tên kết quả (`configs/*.yaml` do Người B giữ).
- Nguồn tải PV/PD ghi phiên bản + commit/hash; PD gộp rồi split lại phải nêu trong mục reproducibility.

**Cost (chốt trước khi chạy, không sửa sau khi thấy kết quả — PLAN §8):**

| Thành phần | Đo bằng | Nguồn |
|---|---|---|
| Compute | GPU-h wall-clock / run | logger trong train script |
| Annotation | #ảnh target có nhãn — báo cả `train` và `train+val` | config + `budget_manifest.csv` |
| Adaptation | phút fine-tune tới early stop | logger |
| Deployment | CPU latency batch=1 (median ± MAD, p95), #params, model size MB | `bench_latency.py` |

- **Latency protocol:** CPU, batch 1, 224×224, `torch.no_grad()`, 50 warmup + 300 measured, lặp 3 lần cùng môi trường, ghi số luồng + CPU model. Dùng median ± MAD vì CPU Kaggle là tài nguyên chia sẻ.
- **Source training recipe:** AdamW lr 3e-4 (head 1e-3), cosine, batch 64, ≤25 epoch, early stopping patience 5 trên PV-val macro-F1, AMP + `channels_last` + `persistent_workers`.
- **Fine-tuning:** (a) linear probe qua cache, (b) full FT lr 1e-4 + 2 epoch warmup head — chọn theo PD-val từng budget, báo cáo cả hai.

---

## 8. Reporting

**Bảng chính (một dòng/run trong `results.csv`: config hash, seed, metrics, GPU-h):**

```
Strategy | Arch | Target labels (train / train+val) | GPU-h | Acc | Macro-F1 | CPU ms (med/p95) | Params | Size
```

Không quy đổi ra tiền. Cách tính công bố trước.

**Bảng tiền thu gọn cho paper:**

| Model | Train data | PV-val macro-F1 | PD-test macro-F1 | Δ | PD-test ECE |
|---|---|---|---|---|---|
| S0 baseline | PV only | | | — | |
| S* survivor | PV only (aug) | | | | |
| + linear probe (budget) | PV + PD-fit (budget) | — | | | |
| + full FT (budget) | PV + PD-fit (budget) | — | | | |
| + foundation probe | PD-fit (budget) frozen | — | | | |

**Figures:**

| # | Figure | Paper (6–8tr) | Luận văn |
|---|---|---|---|
| 1 | Domain-gap bar chart (PV-val vs PD-test) + 95% CI | ✔ | ✔ |
| 2 | **Label-budget curve (money figure): 3 đường + shaded 95% CI** | ✔ | ✔ |
| 3 | PV-val vs PD-test ranking scatter + Kendall tau | ✔ | ✔ |
| 4 | Confusion matrix: zero-shot vs adapted | nếu đủ trang | ✔ |
| 5 | Accuracy vs CPU-latency (3 arch) | — | ✔ |
| 6 | Grad-CAM qualitative | — | ✔ |

Gap statement phải khớp scope từng bản (paper có E+ nhưng không có RQ4; luận văn có RQ4 nhưng framing khác — PLAN §9).

---

## 9. Limitations đã biết (để copy vào paper/luận văn)

1. **PV leaf grouping:** chỉ 3.6% ảnh có `leaf_key` (`… Leaf <n> [Day <d>]`), 665 group >1, max 6 ảnh/group. `StratifiedGroupKFold` loại được phần rò rỉ quan sát được (0.8% dataset nếu bỏ qua, ~450 ảnh trong 3 lớp Tomato), nhưng không loại trừ hoàn toàn với 96.4% còn lại. pHash Hamming ≤6 chỉ cluster ~1% — không nâng ngưỡng (ảnh 256×256 nền đồng nhất, nâng sẽ gộp sai). Đánh giá chính trên PD-test độc lập nên không ảnh hưởng kết luận.

2. **PD nhỏ:** 27 lớp, 2,920 ảnh → PD-val chỉ 263 ảnh (min ~4/lớp), không đủ để tune phức tạp. Kết luận giới hạn ở ResNet-18 baseline cho paper; RQ4 (EfficientNet-B0, MobileNetV3-Small + latency) chỉ trong luận văn (Stage C, 12 runs, ~6.3 GPU-h).

3. **Test-set reuse:** paper chạm PD-test ≤3 lần (Stage B) + RQ3 eval — đã ghi log minh bạch. 3 seeds là mức tối thiểu, ghi rõ limitation về power.

4. **Một cặp domain:** PV→PD là proxy cho field, không đại diện toàn bộ điều kiện ngoài đồng. Roadmap sau bảo vệ: PlantVillage apple → Plant Pathology 2020 (FGVC) (PLAN §15).

---

**Chữ ký (ký trước 26/09/2026):**

- Người A (Data & Protocol): **Người A — đã ký (Claude ghi theo yêu cầu của Người A)**  Ngày: **28/11/2026**
- Người B (Training & Benchmark): **B xác nhận đồng ý qua Zalo ngày 28/11/2026 — Người A ghi thay (chưa phải chữ ký tay của B; lưu ảnh chụp tin nhắn làm bằng chứng)**  Ngày: **28/11/2026**

> **Ghi chú trung thực về thời điểm ký:** chữ ký của Người A được ghi ngày 28/11/2026, **sau** lần unlock
> PD-test duy nhất (A1, 27/11/2026 UTC, xem `test_unlock_log.md`). Nội dung kế hoạch (metric, luật
> "consistent", bootstrap/McNemar, chọn checkpoint theo PV-val) đã có trong repo và trong code
> `pd_test_stats.py` (file sửa lần cuối 22/11/2026 22:46), **trước** khi unlock, và không sửa sau khi xem kết quả PD-test.
> Phần mô tả dữ liệu ở đầu file vẫn là bản v4.2 (24 lớp, `pv_split` v2); protocol thực tế đã chạy là mapping v2
> 27↔27, `pv_split` v3 (xem `DATA_PROVENANCE.md`, PLAN §0). Các luật thống kê không đổi.

*Ký là khóa scope 27/09 — sau đó chỉ được cắt experiment, không được thêm. Nếu Phase 0 chưa pass gate overlap ≥10 lớp trước 27/09 → bỏ mục tiêu nộp tháng 11, quay về timeline v4 gốc.*
