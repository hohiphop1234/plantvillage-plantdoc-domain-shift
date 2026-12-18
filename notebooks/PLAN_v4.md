# PLAN v4 — Kế hoạch thực nghiệm tiểu luận chuyên ngành AI

**Tên đề tài (đã chốt):**
Evaluating and Improving CNN-Based Plant Disease Classification Under Domain Shift:
From Laboratory to Real-Field Conditions

| | |
|---|---|
| Phiên bản | **v4.3 — tái lập kế hoạch sau khi phát hiện lỗi mapping + B3 hỏng** |
| Cập nhật | **T7 28/11/2026, tối** — toàn bộ thực nghiệm xong (B1–B4, A1, C1), có số RQ1–RQ4 (§0.1); báo cáo .docx mẫu HCMUTE bản VN + EN đã dựng (`report/`), tài liệu tham khảo đã đối chiếu; còn điền thông tin và nộp 10/12 · 27/11: B1 xong, survivors S1 + S3 · trước đó (22/11): đã chốt mapping v2 (27↔27), code v4.3 đã kiểm thử trên dữ liệu giả (bản trước: v4.2, ghi 22/09 — lưu ở `PLAN_v4_backup_2026-11-22.md`) |
| Ngày lập | T7 19/09/2026 |
| Dataset | PlantVillage (source) → PlantDoc (target) |
| Hạ tầng | Kaggle GPU P100/T4, quota ~30h/tuần |
| GPU đã dùng (đến 28/11) | **~17.5 GPU-h** (bản 24 lớp: Stage A+B 5.75 · B3 lỗi ~0.6 · B0 ~0.1 · split v3: B1 ~3.4 · B2 ~3.8 · B3 ~2.3 · A1 ~1.4; tính theo thời gian chạy notebook) |
| GPU còn cần | **0** cho kế hoạch đã cam kết (A/B/D/E/E+ xong). Còn lại chỉ là tùy chọn Stage C rút gọn (§10.1) |
| ~~Mốc khóa scope~~ | ~~27/09/2026~~ — **mở lại có kiểm soát cho mapping** (§0) |
| ~~GPU freeze cho paper~~ | ~~19/10/2026~~ — **đã lỡ** |
| ~~Nộp paper~~ | ~~giữa tháng 11/2026~~ — **đã lỡ, dời sau phản biện (28/12)** (§15) |
| **Chốt mapping v2 + pv_split v3** | **T4 25/11/2026** |
| **GPU freeze cho luận văn** | **T5 03/12/2026** mục tiêu · **T7 05/12** hạn chót tuyệt đối (bản cũ: 20/11 — đã lỡ) |
| **Nộp báo cáo hoàn chỉnh (.docx) qua mail cho GVHD** | **hạn khoa: trước T7 12/12/2026** → nhóm gửi **T5 10/12** (chừa 1 ngày dự phòng) |
| GVHD chấm + upload báo cáo lên phiếu chấm online | trước T7 19/12/2026 (việc của GVHD) |
| **Phản biện (GVPB)** | **hoàn tất trước T2 28/12/2026** — online hoặc trực tiếp, do GVPB chủ động; **SV phải tự liên hệ GVPB** để biết lịch |

> Nguồn mốc: kế hoạch nộp và đánh giá POSE/POAI HK1 (26–27) của khoa. Không có buổi "bảo vệ
> giữa tháng 12" như bản cũ ghi — đánh giá gồm điểm GVHD + buổi phản biện với GVPB.

> **Mục tiêu của bản v4.3:** chỉ còn **một đầu ra trước mắt là luận văn**. Paper không
> còn kịp đợt tháng 11 — chuyển thành việc sau phản biện (sau 28/12), dùng lại toàn bộ kết quả luận văn.
> Đọc §0 trước: nó tóm tắt hiện trạng thật và những gì phải làm lại.

---

## 0. Hiện trạng ngày 22/11/2026 và vì sao phải tái lập kế hoạch

### 0.1 Đã có gì

| Hạng mục | Trạng thái | Ghi chú |
|---|---|---|
| Phase 0 (dedup, split PV/PD, đóng băng PD-test) | ✅ | PD-test 1,168 ảnh, SHA `897f21bb...` — **giữ nguyên, không đổi** |
| ~~Stage A (B1, 24 lớp, split v2)~~ | ❌ bỏ (mapping sai) | PV-val macro-F1: S0 .9970 · S1 .9947 · S2 .9973 · S3 .9967 — S2 thực chất không có CutMix |
| ~~Stage B (B2, 24 lớp, split v2)~~ | ❌ bỏ (mapping sai) | S0 .9959±.0011 · S1 .9958±.0011 · S2 .9963±.0009 · tổng 5.75 GPU-h |
| **Stage A (B1 v4.3, 27 lớp, split v3)** | ✅ **27/11** | PV-val macro-F1 seed 0: **S0 .9971** · S1 .9964 · S3 .9963 · S2 .9958 (CutMix có chạy: 191/412 batch) · ngưỡng loại .9771 → **survivors: S1_basic_aug, S3_field_aug** · 12,376 s ≈ 3.4 GPU-h · `mudpieman/b1-stage-a-screening` v2 |
| **Stage B (B2 v4.3)** | ✅ **28/11** | 9 checkpoint (3 config × seed 0–2; seed 0 chép từ B1). PV-val macro-F1 TB 3 seed: S0 .9961 · S1 .9955 · S3 .9967 · 13,735 s · `mudpieman/b2-stage-b-confirmation` v1 |
| **PD-test eval (A1, Người A)** | ✅ **28/11 (UTC 27/11), 6 lần unlock** | `mudpieman/a1-pd-test-unlock` v1, đã ghi `test_unlock_log.md`. **Không chạy lại.** Manifest dựng lại từ phép bù, SHA khớp `897f21bb…` (`DATA_PROVENANCE.md`) |
| → RQ1 (domain gap) | ✅ | PD-test macro-F1 (exact, TB 3 seed, 95% CI): S0 **.133** (.113–.151) · S1 .190 (.167–.208) · S3 .209 (.184–.231); PV-val ~.996 → gap .79–.86 |
| → RQ2 (so với S0, Δ exact) | ✅ | S1 **+.056** (.038–.075) và S3 **+.076** (.054–.097): cả hai **"consistent improvement"** (3/3 seed cùng dấu, McNemar p < .05 mọi seed). BN-adapt (S0 seed 0) +.062 (.036–.089), 1 seed → chỉ mô tả |
| → RQ3 (label budget, PD-test macro-F1) | ✅ | 27 / 108 / 864 / toàn bộ 1,489 nhãn: probe CNN .134/.218/.379/.409 · probe CNN+BN .135/.222/.375/.427 · **probe DINOv2 frozen .351/.531/.701/.719** · full FT CNN .210/.294/.466/– · zero-label CNN .123, CNN+BN .172 |
| → Số nhãn tối thiểu để vượt zero-shot CNN (.123) thêm +5/+10/+15 điểm | ✅ | probe DINOv2: **27/27/27** · full FT: 27/54/108 · probe CNN và CNN+BN: 54/216/432 |
| → PV-val có dự đoán PD-test? | ✅ | **Không**: Kendall τ = −0.028 (p = .92, n = 9 checkpoint) — Figure 3 |
| → RQ4 rút gọn (latency CPU, 2 luồng, batch 1, pretrained) | ✅ | ResNet-18 33.9 ms / 11.2M / 42.8 MB · EfficientNet-B0 31.0 ms / 4.0M / 15.7 MB · MobileNetV3-S 11.1 ms / 1.5M / 6.0 MB |
| Sanity check PD thấp hơn reference range (C1, chỉ PD-val, CPU) | ✅ **28/11** — **không thấy lỗi pipeline** | `B_person/notebooks/C1_pdval_sanity.ipynb` → `mudpieman/c1-pdval-sanity`. Head PV đúng (PV-val acc .998 từ logits đã lưu); map PV→PD khớp tên 27/27; nhãn meta khớp 263/263; ảnh PD đúng lớp (xem `pv_vs_pd_examples.png`), 262/263 RGB. Zero-shot PD-val acc .217, đúng loài cây .449 nhưng 23% đúng cây sai bệnh; model dồn dự đoán vào vài lớp PV (top-5 = 68%, nhiều nhất `Tomato___Late_blight`); 9/27 lớp recall 0. BN-adapt giảm dồn lớp (top-5 = 44%). Tham chiếu ngoài: Goel (Stanford CS231N), MobileNetV2 PV→PD zero-shot 34.55% acc / weighted F1 29.88% trên split test gốc của PlantDoc → baseline của nhóm (acc .15–.18) **thấp hơn**; không so trực tiếp được (metric, split, kiến trúc khác) — ghi là câu hỏi mở trong Limitations, **không** đổi kết quả. (Bản trước dẫn nhầm arXiv 2508.10817 — bài đó không đo PV→PD.) |
| Figures 1–4 + bảng 1–6 | ✅ **28/11** | `B_person/notebooks/B4_figures_tables.ipynb` → Kaggle `mudpieman/b4-figures-tables-v2` (CPU, 30 s), PNG 300 dpi + PDF |
| Stage E/E+ (B3 v4.3) | ✅ **28/11** | `mudpieman/b3-stage-d-e-e-plus-v2` (8,268 s): checkpoint nguồn = S0 seed 0 (PV-val cao nhất .9971); feature CNN/CNN+BN/DINOv2; BN-adapt; probe curve PD-val; latency CPU. (B3 bản 08/10 hỏng, §0.3) |
| Stage D (full FT trên PD) | ✅ **28/11** | 6 budget × 3 seed = 18 checkpoint trong B3-v2, eval PD-test ở A1 |
| Stage C (RQ4) | ❌ chưa chạy | chỉ có latency ResNet-18 pretrained: 31.06 ± 1.00 ms, 11.19M params, 42.8 MB |
| `analysis_plan.md` | ❌ **chưa ai ký — kể cả khi đã unlock PD-test 28/11** | phải ghi trung thực vào Ch.3/Limitations; ký ngay, ghi đúng ngày |
| **Mapping v2** | ✅ **chốt 22/11** | 27 PV ↔ 27 PD, 1:1 · 21 exact + 6 approximate + 11 excluded · kappa 0.971 (§4) |
| **Code v4.3** (`B_person/`) | ✅ viết xong, ❌ chưa lên Kaggle | sửa 8 lỗi B3 + CutMix + luật survivor; B1→B2→B3→A1 chạy hết trên dữ liệu giả (CPU) · `src/class_list.py` = **v2** · chi tiết `B_person/CHANGES_v4.3.md` |
| `pv_split.csv` v3 | ✅ **27/11** | 36,845 ảnh · 26,318/5,267/5,260 · SHA `26375d94…` · Kaggle `mudpieman/pv-split-v3` (private) |
| Code v4.3 trên Kaggle | ✅ **27/11** | `mudpieman/b-person-training` version 2 |

### 0.2 Lỗi nghiêm trọng nhất: label mapping sai (phát hiện 22/11)

1. **8 lớp healthy của PD bị loại nhầm** với lý do "PD has no X healthy class". Quy ước PD:
   lớp không có tên bệnh là healthy (`Apple_leaf`, `Tomato_leaf`, `grape_leaf`, …) — chính
   bản probe PD ở Phase 0 đã ghi điều này, và mapping đã áp đúng cho `Bell_pepper_leaf`.
   Bị loại: Raspberry_leaf 119 · Blueberry_leaf 117 · Peach_leaf 112 · Apple_leaf 88 ·
   grape_leaf 75 · Soyabean_leaf 65 · Cherry_leaf 57 · Tomato_leaf 52 = **685 ảnh ≈ 23% PD**.
2. **Ghép sai:** `Strawberry_leaf` (healthy) ghép với `Strawberry___Leaf_scorch`; hai cặp sai
   cây (`Apple___Black_rot`→`grape_leaf_black_rot`, `Cherry___Powdery_mildew`→`Squash_Powdery_mildew_leaf`)
   vẫn để approximate; 4 lớp PV dồn vào `grape_leaf_black_rot` dù Esca/Leaf blight là bệnh khác.
3. **Ba nguồn không khớp:** `class_mapping.csv` = 23 mapped · `DATA_PROVENANCE.md` = 24 (liệt
   kê apple black rot + spider mites là excluded) · `src/datasets.py` (code train thật) = 24 gồm
   cả Apple_Black_rot và Spider_mites — lớp Spider_mites không có ảnh PD nào.
4. **Không có bằng chứng review độc lập:** `class_mapping_Bdone.xlsx` có cột `reviewer_A`
   trống; trong `class_mapping.csv` ba cột `reviewer_A`/`reviewer_B`/`resolution` giống hệt nhau
   ở cả 38 dòng, và `reviewer_B` không khớp file của B (Spider_mites, Target_Spot, Peach_BS).
   Con số "A: 17 exact+5 approx, B: 8 exact+17 approx" ở §14 bản cũ **không có file gốc**.

**Hệ quả:** model 24 lớp chỉ phủ 19/27 lớp PD → ~1/4 PD-test là lớp model không thể đoán
đúng. RQ1 đo sai độ suy giảm, budget 0 của RQ3 không tính được. Toàn bộ checkpoint Stage A/B
gắn với label space này.

> **ĐÃ QUYẾT (22/11): chọn mapping v2.** Kết quả ở §4 "Kết quả mapping v2". Phương án dự phòng
> 24 lớp bên dưới chỉ còn dùng nếu train lại A+B không kịp trước GPU freeze.

**Hướng xử lý:** review lại mapping **độc lập** → nếu xác nhận,
label space trở thành **27 lớp PV ↔ 27 lớp PD, ghép 1:1**, mọi ảnh PD-test đều đánh giá được.
PD split **không đổi** (đã chia trên 27 lớp). Chỉ phải sinh lại `pv_split` v3 và train lại A+B.
Ước tính PV sau mapping mới ~35k ảnh (+~18%) → train lại A+B ~6.8 GPU-h.

> **Phương án dự phòng** (nếu không kịp train lại): giữ 24 lớp, báo cáo kết quả trên 19 lớp PD
> có tương ứng, ghi rõ trong Limitations là 685 ảnh healthy bị loại do lỗi mapping. Rẻ hơn
> nhưng là điểm yếu hội đồng dễ chỉ ra.

### 0.3 Vì sao B3 hỏng (chạy 08/10)

> **Cả 8 lỗi đã sửa trong code v4.3** (22/11). Notebook mới dừng ngay khi lỗi, thiếu file, sai
> phiên bản mapping hoặc sai SHA. Bản cũ lưu ở `B3_..._OLD_v4.2.ipynb`.

| # | Lỗi | Sửa |
|---|---|---|
| 1 | `ImagePathDataset` trả 2 giá trị, `extract_features.py` cần 3 → crash cả CNN lẫn DINOv2 | trả thêm `image_id` (tùy chọn `return_id`) |
| 2 | Fallback CLIP thiếu `open_clip` | `pip install open_clip_torch` hoặc bỏ fallback (DINOv2 tải được) |
| 3 | PD_ROOT sai; `extract_features.py` tự ghép `pv_root.parent/"plantdoc-dataset"`, không có `--pd-root` | thêm `--pd-root`, hardcode đường dẫn Kaggle `/kaggle/input/datasets/<owner>/<slug>` |
| 4 | `bn_adapt.py` không tìm thấy 1,489/1,489 ảnh → forward **ảnh đen**, vẫn lưu checkpoint | raise lỗi khi thiếu ảnh; **xóa `bn_adapt.pt` cũ** |
| 5 | Nhãn PD = thứ tự `pd_class` tính riêng từng split, chưa map sang lớp PV | load `class_mapping` v2, lưu cả `pd_label` toàn cục và `pv_label` |
| 6 | `BEST_CKPT` = file đầu tiên `rglob` thấy (S1 seed1) — vi phạm §5 luật 3 | chọn theo `results.csv`, PV-val macro-F1 cao nhất |
| 7 | `rglob` toàn `/kaggle/input` mất ~25 phút GPU | hardcode đường dẫn |
| 8 | `|| echo` nuốt mọi lỗi | bỏ; thêm `assert` file output tồn tại sau mỗi bước |

### 0.4 Vấn đề phương pháp cần viết lại

- **CutMix chưa từng được cài đặt (phát hiện 22/11):** `transforms.py` ghi "handled in engine" nhưng
  `engine.py` không có CutMix; config S2 giống hệt S1 ngoài các key `cutmix*` không ai đọc. → Kết quả
  "S2 CutMix" ở B1/B2 thực chất là S1 chạy với config hash khác. Đã cài CutMix (α=0.2, p=0.5) trong
  `engine.py` bản v4.3 — **mọi so sánh S1 vs S2 cũ không dùng được**, chỉ dùng kết quả train lại.

- **Chọn survivor lệch luật:** Stage A giữ S1 (.9947, thấp nhất) mà bỏ S3 (.9967). Khi train
  lại phải chọn đúng luật: 2 strategy có PV-val cao nhất sau khi qua ngưỡng baseline − 2 điểm.
  **Nguyên nhân (tìm ra 22/11):** notebook B1 cũ lấy 2 strategy *đầu tiên theo thứ tự config*
  vượt ngưỡng, không sắp theo F1. Đã sửa trong B1 v4.3 (sắp giảm dần, ghi `survivors.json`).
  **Kết quả chạy lại 27/11:** chọn đúng luật S1 (.9964) + S3 (.9963), loại S2 (.9958). Chênh giữa
  3 strategy chỉ 0.0006 và cả 4 config chỉ 0.0013 → thứ hạng ở đây gần như ngẫu nhiên; ghi nhận, không sửa luật.
- **PV-val bị trần (~0.996, chênh < độ nhiễu seed):** Kendall tau giữa PV-val và PD-test với
  3 điểm gần như vô nghĩa (tau chỉ nhận ±1/3, ±1). Claim phụ 2 phải đổi cách nói: *"PV-val
  bão hòa nên không phân biệt được strategy, trong khi PD-test thì có"* — đo bằng việc khoảng
  PV-val giữa các strategy nằm trong CI seed còn khoảng PD-test thì không. Kendall tau giữ lại
  làm số phụ, không làm contribution chính.

---

## Framing dùng trong Abstract / Chương 1

> This study quantifies the performance degradation of ImageNet-pretrained CNN
> classifiers when transferred from laboratory-like leaf images (PlantVillage) to
> real-world field images (PlantDoc), and evaluates whether low-cost adaptation
> strategies — domain-oriented data augmentation and limited-label fine-tuning —
> can mitigate this shift under a single fixed evaluation protocol.

Ba định nghĩa **phải viết rõ trong Chương 3** để không bị hội đồng bắt bẻ:

- **Source domain** = PlantVillage: ảnh lá đơn, nền kiểm soát, gọi là
  *laboratory-like*, không gọi là *laboratory-verified*.
- **Target domain** = PlantDoc: ảnh thu từ web trong điều kiện thực địa; là một
  **proxy** cho field conditions, không đại diện toàn bộ điều kiện ngoài đồng.
- **Low-cost** = không thu dữ liệu quy mô lớn, không train from scratch, không cần
  GPU cluster. Ngân sách được đo bằng các đại lượng ở §8.

---

## 1. v4 khác v3 ở đâu

| Vấn đề trong v3 | Tối ưu ở v4 |
|---|---|
| ~54 run đầy đủ seed cho mọi strategy | Thiết kế 2 tầng: screening 1 seed → confirmation 3 seeds chỉ cho survivor. ~40 run nhưng chỉ ~20 GPU-h |
| Exp 4 = 18–30 run fine-tune trên GPU | Cache feature một lần → learning curve chạy bằng sklearn trên CPU, dày hơn nhiều, gần như 0 GPU |
| RQ3 chỉ 4–6 điểm, 3 seed, CI rộng | 8 budget × 10 lần resample × 3 seed = 240 fit, CI hẹp, miễn phí |
| Mỗi phân tích mới = rerun | Lưu logits/predictions một lần → confusion matrix, bootstrap, McNemar, Grad-CAM candidate đều lấy từ cache |
| Model selection dựa PD-val nhưng vẫn gọi là zero-shot | Tách rõ: RQ2 select trên PV-val (zero target labels), PD-val chỉ dùng cho RQ3 — và biến sự khác biệt đó thành một finding |
| GPU freeze 15/11, viết dồn cuối | **Freeze 19/10 cho paper**, track viết chạy song song từ tuần đầu |
| AdaIN, Grad-CAM là extension "nếu còn thời gian" | Extension bắt buộc phải zero-GPU, nếu không thì cắt thẳng |

### v4.1 thêm gì so với v4

| Thay đổi | Lý do |
|---|---|
| Stage E+ : foundation probe (DINOv2/CLIP) + BN-stats adaptation | Lấp hai lỗ hổng chí tử của paper với ~0.6 GPU-h, ride trên feature cache đã có |
| Stage C ra khỏi critical path, chạy trong tháng 11 | C chiếm 1/3 GPU nhưng chỉ phục vụ RQ4 — phần yếu nhất về mặt paper |
| Track viết song song từ 19/09, không đợi chạy xong | Intro/Related Work/Methodology không phụ thuộc con số nào |
| GPU freeze 19/10 (paper) và 20/11 (luận văn) | Hai đầu ra, hai mốc khóa |
| §15 đường ra paper | Venue, scope, title, ba lỗ hổng reviewer sẽ nhắm |

---

## 2. Mô hình chi phí — một công thức duy nhất

```
GPU-hours ≈ N_arch × N_strategy × N_seed × t_train(PV)
```

Mọi thứ khác (zero-shot eval, fine-tune trên PD, linear probe, learning curve,
latency bench, toàn bộ phân tích) là hằng số nhỏ. Vì vậy tối ưu = **giảm tích 4 số
hạng đó**, không phải giảm chất lượng từng run.

Ba đòn giảm:

1. **N_strategy** — screening 1 seed loại strategy bị dominated trước khi trả giá 3 seed.
2. **N_arch** — strategy sweep chỉ trên 1 backbone; 2 backbone còn lại chỉ chạy ở 2
   điểm đầu–cuối (baseline và best strategy), đủ cho RQ4.
3. **t_train** — PV subset sau mapping nhỏ hơn PV đầy đủ đáng kể, cộng AMP +
   early stopping.

### Ngân sách chốt trước

| Stage | Nội dung | Runs | GPU-h | Thuộc |
|---|---|---|---|---|
| A | Screening: 4 strategy × ResNet-18 × seed 0 | 4 | ~2.0 | paper + LV |
| B | Confirmation: baseline + 2 survivor × seed 1,2 | 6 | ~3.0 | paper + LV |
| D | Full fine-tune trên PD (ResNet-18): 6 budget × 3 seed | 18 | ~0.9 | paper + LV |
| E | Feature extraction cho linear probe | — | ~0.2 | paper + LV |
| **E+** | **Foundation probe (DINOv2/CLIP) + BN-stats adaptation** | — | **~0.6** | **paper + LV** |
| C | Arch sweep: 2 arch × {baseline, best} × 3 seed | 12 | ~6.3 | **chỉ LV** |
| — | Rerun / buffer | — | ~4.0 | |
| **Tổng** | | **~40** | **~17–21** | |

Nằm trong 1–2 tuần quota Kaggle, thay vì rải suốt 2 tháng.

**Thứ tự chạy đổi so với v4:** Stage C bị đẩy xuống **sau** D/E và ra khỏi critical path của
paper. C chiếm 1/3 ngân sách GPU nhưng chỉ phục vụ RQ4 — phần yếu nhất về mặt paper. Chạy C
trong tháng 11, song song lúc đang chờ/sửa bản nộp.

### Stage E+ — hai baseline rẻ, bắt buộc cho paper

Cả hai **ride trên feature cache** ở §6 nên gần như không tốn thêm gì, nhưng thiếu chúng thì
reviewer đóng bài vì thiếu đối chứng:

| Baseline | Cách làm | Chi phí | Lấp lỗ hổng nào |
|---|---|---|---|
| **Foundation probe** | forward DINOv2 (hoặc CLIP) **một lần** qua PD-fit/val/test → logistic regression trên feature | ~0.4 GPU-h, không train | "sao chỉ có CNN, 2027 rồi" — và nó thành đường thứ ba trên learning curve |
| **BN-stats adaptation** | recompute batch-norm statistics trên ảnh PD **không nhãn**, không backprop | ~0.2 GPU-h | "sao không so với domain adaptation đã công bố" |

> Không hoãn E+ sang sau bảo vệ. Nó chỉ là thêm một nhánh vào `extract_features.py` vốn đã
> phải viết; hoãn nghĩa là dựng lại môi trường và chạy lại toàn bộ eval.

---

## 3. Luận điểm: 1 chính + 3 phụ

**Claim chính** (khớp chữ *Improving* trong title):

> Dưới một protocol PV→PD cố định, augmentation không dùng nhãn target chỉ thu hồi
> được một phần nhỏ khoảng cách domain, trong khi một lượng nhãn target rất nhỏ mang
> lại phần lớn mức cải thiện — và nhóm định lượng chính xác "rất nhỏ" là bao nhiêu ảnh.

**Claim phụ:**

1. **Vị trí lỗi** — domain gap tập trung ở lớp nào, kiểu confusion nào
   (per-class F1 + confusion matrix).
2. **Source-domain validation là proxy yếu** để xếp hạng strategy cho target domain —
   đo bằng Kendall tau giữa thứ hạng trên PV-val và trên PD-test. Zero GPU, lấy từ
   cache. Đây là contribution phương pháp luận rẻ nhất và dễ bảo vệ nhất.
3. **Trade-off** accuracy/macro-F1 với cost triển khai (GPU-h, số nhãn, CPU latency,
   params, size).

> Nếu mọi strategy đều thất bại, claim chính vẫn đứng: "augmentation không đủ, nhãn
> target là điều kiện cần" là một kết quả hợp lệ và có ích. Plan này được thiết kế để
> **không phụ thuộc vào việc kết quả có đẹp hay không**.

### Research questions khớp 1–1 với experiment

| RQ | Câu hỏi | Trả lời bởi | Trạng thái |
|---|---|---|---|
| RQ1 | Hiệu năng suy giảm bao nhiêu khi PV→PD zero-shot, lỗi tập trung ở đâu? | Stage B | Core — paper |
| RQ2 | Augmentation (không dùng nhãn target) cải thiện được bao nhiêu? | Stage A + B | Core — paper |
| RQ3 | Cần bao nhiêu ảnh target có nhãn để đạt mức cải thiện nhất định? | Stage D + E + E+ | Core — paper |
| RQ4 | Trade-off accuracy vs cost giữa 3 kiến trúc? | Stage C | Phụ — **chỉ luận văn** |

---

## 4. Dữ liệu, mapping, split

### PlantVillage (source)

- Chỉ dùng biến thể **color**, chỉ ảnh gốc — loại mọi ảnh đã augment sẵn có trong một
  số bản phát hành.
- **Đã kiểm thực nghiệm (26/09):** 54,305 ảnh / 38 lớp. Tên file **không mã hóa
  leaf-level ID**:
  - UUID trước `___` là per-image (54,305 group / 54,305 ảnh).
  - Phần `source code` là mã lab (`RS_HL`, `UF.GRC_YLCV_Lab`), group lớn nhất
    **9,560 ảnh** → vô dụng để split.
  - 0 ảnh trùng byte-for-byte (mẫu 2,000).
  - pHash Hamming ≤ 6 trên 3 lớp đại diện: **1.00–1.01 ảnh/cluster**, max 2.
  → **Không có group structure để khai thác.** Không nâng ngưỡng pHash lên 10/14:
  ảnh PV là 256×256 nền đồng nhất, nâng ngưỡng sẽ gộp sai các lá *khác nhau* cùng lớp.
- **Duplicate theo tên file (bước 1c, đã chạy):** chuẩn hóa stem (bỏ hậu tố `copy`) →
  53,506 group, 628 group có >1 ảnh, 799 ảnh dư (1.5%). Kiểm bằng MD5 + pHash:
  - **21/628 group trùng byte-for-byte** → duplicate thật, loại bớt.
  - 607 group còn lại: median pHash distance **31** (ngẫu nhiên ≈ 32) → **không phải**
    duplicate về pixel. pHash không bất biến với rotation/crop nên con số này không
    loại trừ khả năng cùng một lá.
- **PV có leaf-level identifier, nhưng chỉ ở một góc nhỏ dataset (bước 1d, đã chạy).**
  Tên file một số lớp chứa số lá, và cùng một lá xuất hiện ở nhiều thời điểm:
  ```
  GHLB_PS Leaf 24 Day 13     ─┐ cùng lá 24,
  GHLB_PS Leaf 24 Day 16     ─┘ chụp 2 ngày khác nhau
  ```
  Gom theo key đã bóc `" Day N"` và hậu tố `copy`:

  | Chỉ số | Giá trị |
  |---|---|
  | Group | 53,442 (1.02 ảnh/group) |
  | Group > 1 ảnh | 665 · **group lớn nhất chỉ 6 ảnh** |
  | Ảnh trong group > 1 | 1,528 (**2.8%**) |
  | Độ phủ pattern `Leaf <số>` | **1,950 ảnh (3.6%)** |
  | Lớp có ID | chỉ 3: `Tomato___Late_blight` 52% · `Tomato___healthy` 37% · `Tomato___Bacterial_spot` 17% · **35 lớp còn lại 0%** |

- **QUYẾT ĐỊNH (chốt 26/09): dùng `GroupShuffleSplit` với `groups = leaf_key`, nhưng
  KHÔNG coi group-aware là đóng góp.**
  - *Vì sao vẫn dùng:* chi phí bằng không. Một lần gọi `GroupShuffleSplit` xử lý cả
    53,442 group (group một-ảnh hoạt động y như stratified thường), không cần code hai
    nhánh. Loại được phần rò rỉ **quan sát được** thì không có lý do gì bỏ qua.
  - *Vì sao không quảng cáo:* 3.6% coverage. Nói "group-aware splits" như một điểm mạnh
    của protocol là overclaim, reviewer kiểm là thấy ngay.
  - *Độ lớn rò rỉ nếu bỏ qua:* split ngẫu nhiên xé ~30% của 665 group → ~450 ảnh
    (0.8% dataset) rò rỉ, dồn vào 3 lớp Tomato. Tác động lên PV-val cỡ vài phần mười
    điểm phần trăm. **Không đổi kết luận nào**, nhưng đủ để báo cáo được là đã xử lý.
  - Loại **21 group trùng byte-for-byte** trước khi split (bước 1c).
  - Stratify theo lớp vẫn giữ: dùng `StratifiedGroupKFold` để có đồng thời cả hai.
- **Limitation, bản chính thức để copy vào luận văn / paper:**

  > PlantVillage does not distribute leaf-level identifiers as metadata. We recover a
  > partial grouping from the file-naming convention (`… Leaf <n> [Day <d>]`), which
  > covers 1,950 of 54,305 images (3.6%), concentrated in three tomato classes. Splits
  > are produced with `StratifiedGroupKFold` over this key, so the leaf-level overlap we
  > can observe does not cross split boundaries; 21 byte-identical duplicate groups were
  > removed beforehand. For the remaining 96.4% of images no grouping signal is
  > available, and perceptual-hash near-duplicate detection (Hamming ≤ 6) clusters only
  > ~1% of them, so we cannot rule out that multiple images of one leaf fall in different
  > splits. This may inflate PlantVillage validation accuracy by a small margin. It does
  > not affect our main conclusions, which are all measured on PlantDoc test data — a
  > fully independent dataset collected by different authors.

  Ba điểm khiến đoạn này đứng được trước reviewer: **con số cụ thể** thay vì "we ensure
  no leakage", **nói rõ phần không xử lý được**, và **giải thích vì sao nó không phá kết
  luận**. Đa số paper trên cặp dataset này không có đoạn nào tương đương.
- Train **trực tiếp trên subset lớp đã mapping** (không train 38 lớp rồi mới cắt) —
  vừa đúng về label space, vừa rẻ hơn.

### PlantDoc (target)

- Dùng bản **classification** (ảnh đã crop theo lớp). Ghi rõ phiên bản + commit/hash
  nguồn tải.
- **Đã kiểm thực nghiệm (26/09):** 2,922 ảnh / **28 lớp** (không phải 27 như bản nháp
  trước). 0 ảnh lỗi, 0 ảnh < 64px. Kích thước median 640×561, nhỏ nhất 115×69.
- **PD có sẵn thư mục `train/` và `test/`.** Plan **gộp cả hai rồi tự split lại** —
  không dùng split gốc, vì split gốc không stratified theo nhu cầu của ta và không có
  manifest kiểm chứng được. Nêu rõ điều này trong mục reproducibility.
- Tiền xử lý **trước khi split**: loại ảnh lỗi/không đọc được, ảnh < 64px (thực tế: 0);
  chạy near-duplicate clustering bằng **pHash (Hamming ≤ 6)** hợp với **cosine ≥ 0.95**
  trên embedding ImageNet. Mỗi cluster là một group.
- **Lớp quá nhỏ — quy tắc loại:** lớp có < 10 ảnh **bị loại khỏi label space**, vì không
  thể stratify qua test/val/fit (cần tối thiểu ~3/1/6). Thực tế có **1 lớp bị loại:**
  `Tomato_two_spotted_spider_mites_leaf` (**2 ảnh**). Ghi vào `class_mapping.csv` với
  `mapping_type = excluded`, `reason = "n_pd < 10, không đủ để stratified split"`.
  → label space thực tế: **27 lớp PD**, 2,920 ảnh.

Split PD, khóa ngay Phase 0 (số thực tế sau khi loại lớp < 10 ảnh):

```
PD-test   40%  ≈ 1,168 ảnh     → đóng băng, pd_test_manifest.csv + SHA256
PD-pool   60%  ≈ 1,752 ảnh
  PD-val    15% của pool ≈ 263  → mọi quyết định fine-tuning
  PD-fit    85% của pool ≈ 1,489 → nguồn lấy budget nhãn
```

- Nếu PlantDoc không có metadata cây/cảnh chụp: nêu rõ đây là **limitation**, và group
  chỉ dựa trên duplicate clustering.

### Label mapping

> **v4.3 — mapping v1 bị hủy (xem §0.2).** Làm lại thành `class_mapping_v2.csv` trước T4 25/11:
> 1. A và B **mỗi người điền một file riêng** (`mapping_v2_A.csv`, `mapping_v2_B.csv`), không xem
>    file của nhau. Lưu cả hai file gốc vào repo — đó là bằng chứng cho raw agreement.
> 2. So hai file → áp luật bảo thủ bên dưới → `class_mapping_v2.csv` + raw agreement/kappa thật.
> 3. Ràng buộc kiểm bằng script: mỗi `pd_class` được ghép **tối đa một** `pv_class` cho
>    exact subset; không có cặp khác cây; danh sách lớp trong `src/datasets.py`,
>    `05_make_pv_split.py` và `DATA_PROVENANCE.md` phải **sinh từ cùng file** này, không gõ tay.
> 4. Sinh lại `pv_split.csv` **v3**, SHA mới, Kaggle Dataset version mới (không ghi đè v2).

#### Kết quả mapping v2 (chốt CN 22/11/2026)

Gộp bằng `notebooks/08_check_mapping.py` (luật bảo thủ bên dưới), 0 lỗi, 0 cảnh báo.

| | exact | approximate | excluded |
|---|---|---|---|
| Reviewer A | 21 | 6 | 11 |
| Reviewer B | 22 | 5 | 11 |
| **Chốt** | **21** | **6** | **11** |

- **27 lớp PV ↔ 27 lớp PD, ghép 1:1.** PD phủ 2,920/2,920 ảnh (100%); exact subset 2,091 ảnh PD.
  PV được ghép 36,866 ảnh (trước dedup/split).
- **Đồng thuận:** raw agreement 0.974 (37/38), Cohen's kappa 0.971 (chỉ loại: 0.954).
  Bất đồng duy nhất: `Tomato___Leaf_Mold` (A approximate, B exact) → **approximate**.
  Không có bất đồng về disease concept → không cần hỏi GVHD.
- **6 cặp approximate** (tên lớp PD chung hơn PV): Cedar_apple_rust→Apple_rust_leaf ·
  Corn Common_rust→Corn_rust_leaf · Corn Northern_Leaf_Blight→Corn_leaf_blight ·
  Pepper Bacterial_spot→Bell_pepper_leaf_spot · Tomato Leaf_Mold→Tomato_mold_leaf ·
  Tomato YLCV→Tomato_leaf_yellow_virus.
- **11 lớp PV excluded:** Apple Black_rot · Cherry Powdery_mildew · Corn healthy · Grape Esca ·
  Grape Leaf_blight · Orange HLB · Peach Bacterial_spot · Potato healthy · Strawberry Leaf_scorch ·
  Tomato Spider_mites (lớp PD chỉ 2 ảnh, đã loại) · Tomato Target_Spot.
- File: `mapping_v2_A.csv` (SHA `562329b1…`), `mapping_v2_B.csv` (SHA `b4fa243e…`),
  `class_mapping_v2.csv` (SHA `cd9e3cb7…`), `mapped_classes.txt` (SHA `313028f9…`),
  `mapping_agreement.md`, `B_person/src/class_list.py` (v2).
- **Ghi chú quy trình, phải viết trung thực trong Chương 3:**
  - Bản của A là bản nháp do AI soạn theo luật bảo thủ, sau đó A duyệt.
  - B nộp file theo nhãn riêng (`broad`/`unmapped`/`exact_train_only`) và tên PD có dấu cách.
    File được chuyển đổi cơ học sang định dạng mẫu, không đổi quyết định nào; bản gốc là
    `mapping_v2_B_filled.csv`.
  - **Cần xác nhận với B** là B điền trước khi xem file A: file B lưu 23:49, sau file A
    (23:46) 3 phút. Nếu không độc lập thì báo kappa kèm ghi chú, không gọi là "independent".

File `class_mapping.csv`, chốt **trước Stage A**, 2 reviewer độc lập:

```
pv_class, pd_class, crop, disease_concept,
mapping_type(exact|approximate|excluded), reason,
reviewer_A, reviewer_B, resolution, n_pv, n_pd
```

- Kết quả chính báo cáo trên **exact-match subset**; approximate subset để phụ lục.
- Báo cáo số lớp và số ảnh bị loại ở mỗi bên, kèm per-class count sau mapping.
- Overlap thực tế **phải chốt bằng bảng của nhóm**, không trích số từ paper khác.

**Quy tắc review với 2 người** (xem §11): `reviewer_A` và `reviewer_B` chính là hai thành
viên nhóm, điền **độc lập** trước khi so kết quả. Vì không có người thứ ba làm
tie-breaker, luật giải quyết bất đồng phải bảo thủ:

| Tình huống | Xử lý |
|---|---|
| A và B đều ghi `exact` | → `exact` |
| Một bên `exact`, bên kia `approximate` | → `approximate` (không lấy `exact`) |
| Một bên `excluded` | → `excluded` |
| Không thống nhất được disease concept | → `excluded`, ghi lý do, hỏi GVHD nếu ảnh hưởng > 2 lớp |

Báo cáo **tỷ lệ đồng thuận ban đầu** giữa A và B (raw agreement, hoặc Cohen's kappa nếu
đủ số lớp) trong Chương 3 — đây là bằng chứng mapping không tùy ý.

### Preprocessing

resize 256 → crop 224 (random khi train, center khi eval), ImageNet mean/std.
Val/test **không** augment.

---

## 5. Protocol hai tầng (vừa rẻ vừa chặt)

### Stage A — screening

seed 0, ResNet-18, **chỉ đánh giá trên PV-val**. Bốn strategy:

| ID | Strategy | Nội dung |
|---|---|---|
| S0 | baseline | không augment (ngoài crop/flip mặc định tối thiểu) |
| S1 | basic aug | flip, rotation ±20°, RandomResizedCrop(0.7–1.0), color jitter nhẹ |
| S2 | CutMix | α = 0.2, chốt trước |
| S3 | field-oriented aug | Gaussian blur, random erasing, perspective, strong color jitter |

**Luật loại:** strategy nào có PV-val macro-F1 thấp hơn baseline > 2 điểm thì loại
(dấu hiệu aug phá source fitting). Giữ **tối đa 2 survivor**.

### Stage B — confirmation

3 seeds cho baseline + survivor. Đánh giá trên **PD-test đúng một lần** cho mỗi config.

> **Vì sao rẻ hơn và chặt hơn cùng lúc:** số lần chạm PD-test giảm từ ~10 xuống 3, nên
> test set giữ được vai trò *confirmatory*, đồng thời cắt được ~1/3 số run.

### Luật khóa test set

1. **PD-test đóng băng từ Phase 0**, có manifest + SHA256.
2. Mọi quyết định về strategy / hyperparameter / checkpoint cho **RQ2 chỉ dựa PV-val**.
   **PD-val chỉ dùng cho RQ3**.
3. "Model tốt nhất" = checkpoint có **PV-val macro-F1** cao nhất, seed protocol cố định.
   **Không** phải model có PD-test cao nhất.
4. Mỗi lần eval PD-test ghi vào `test_unlock_log.md` (ngày, config hash, lý do). Luận văn
   báo cáo **tổng số lần unlock**.
5. **Chỉ Người A được chạy eval trên PD-test** (xem §11). Người B chạy mọi thứ trên
   PV-val và PD-val. Tách quyền như vậy biến luật khóa test set thành một ràng buộc thực
   tế chứ không chỉ là lời hứa — với nhóm 2 người, đây là cách rẻ nhất để enforce.

### Điểm tinh tế phải viết rõ trong Chương 3

Chọn strategy trên PV-val có thể **không** trùng với thứ hạng thật trên PD-test. Nhóm
không che điều đó — nhóm **báo cáo** nó (claim phụ 2). Nếu chọn theo PD-val thì số nhãn
của PD-val phải được **cộng vào annotation cost** và setting không còn là zero-label nữa.

---

## 6. Đòn tối ưu chính cho RQ3: cache feature

Thay vì fine-tune trên GPU cho từng mức nhãn:

```
1. Với mỗi checkpoint PV: forward MỘT LẦN qua PD-fit, PD-val, PD-test
   → lưu penultimate features (.npy, float16) + logits
2. Learning curve = fit logistic regression trên features đã cache (CPU, vài giây/fit)
3. 8 budget × 10 lần resample ngẫu nhiên × 3 seed = 240 fit ≈ vài phút CPU
```

**Budget (đã hiệu chỉnh theo PD-fit thực tế ≈ 1,489 ảnh):**

```
{0, 27, 54, 108, 216, 432, 864, all}
 │   │                          └─ 58% của all: điểm cuối trước khi bão hòa
 │   └─ 1 ảnh/lớp (27 lớp) — sàn thấp nhất có nghĩa
 └─ zero-shot / zero-label
```

Diễn giải cho người đọc: **1, 2, 4, 8, 16, 32 ảnh mỗi lớp, rồi all**. Cách này đọc dễ
hơn số tròn thập phân, và mỗi rung là một mức annotation cost có thật.

- stratified, sàn ≥ 1 ảnh/lớp
- **lồng nhau** (`S27 ⊂ S54 ⊂ S108 ⊂ ...`) để curve đọc được và giảm variance
- **Lưu ý về lớp thiểu số:** PD rất mất cân bằng (min sau khi loại lớp 2 ảnh: ~38,
  max: ~268). Từ rung 432 trở lên, các lớp nhỏ **cạn ảnh** trước các lớp lớn →
  sampler phải chuyển từ class-balanced sang **lấy hết lớp nhỏ + phân bổ phần dư theo
  tỉ lệ**. Ghi số ảnh/lớp thực tế của mỗi rung vào `budget_manifest.csv` để hình có
  chú thích trung thực.
- `all` = toàn bộ PD-fit (1,489), **không** phải một rung stratified — nói rõ trong caption.

**Full fine-tune** vẫn chạy trên GPU nhưng chỉ 6 budget × 3 seed, mỗi run ~2–3 phút vì
PD-fit rất nhỏ.

Kết quả: **3 đường trên cùng một hình** (Figure 2, money figure ở §13):

| Đường | Nguồn | Đọc được gì |
|---|---|---|
| Linear probe trên CNN feature | Stage E, CPU | ngưỡng nhãn khi đóng băng backbone |
| Full fine-tune | Stage D, GPU | điểm giao với linear probe = khuyến nghị triển khai |
| **Foundation probe (DINOv2/CLIP)** | Stage E+ | feature tốt hơn dịch cả đường cong lên bao nhiêu |

Hai điểm giao nhau đều là finding: linear probe × full FT cho biết dưới ngưỡng X ảnh thì nên
đóng băng backbone; còn khoảng cách giữa foundation probe và hai đường CNN cho biết **chọn
feature tốt hơn có đáng giá hơn mọi adaptation trick hay không**.

**Deliverable RQ3:**

- Hình `macro-F1 vs #target labels` với shaded 95% CI, 3 đường
- Bảng "số nhãn tối thiểu để đạt +5 / +10 / +15 điểm macro-F1 so với zero-shot", một cột mỗi đường

So với v3: cùng một câu hỏi, CI hẹp hơn nhiều, thêm một baseline hiện đại, chi phí GPU gần bằng 0.

---

## 7. Cache predictions → phân tích miễn phí

Mỗi lần eval, lưu `predictions/{config_hash}_{seed}_{split}.parquet` gồm:

```
image_id, y_true, y_pred, logits
```

Từ đó, **không cần GPU**:

- confusion matrix (normalized)
- per-class F1
- bootstrap 95% CI (2,000 resample)
- paired bootstrap cho Δ giữa 2 strategy
- McNemar test trên cùng tập ảnh
- Kendall tau: PV-val ranking vs PD-test ranking
- calibration / ECE
- chọn ảnh cho Grad-CAM (lấy đúng các case sai với confidence cao nhất)

Nhờ đó **Grad-CAM và error analysis trở thành extension zero-GPU**, tức gần như chắc
chắn làm được thay vì "nếu còn thời gian".

---

## 8. Model, recipe, cost

### Kiến trúc

| Vai trò | Model | Dùng ở |
|---|---|---|
| Backbone chính | ResNet-18 (ImageNet-pretrained) | toàn bộ strategy sweep |
| So sánh | EfficientNet-B0 | Stage C (chỉ luận văn) |
| So sánh | MobileNetV3-Small | Stage C (chỉ luận văn) |
| **Feature extractor (frozen)** | **DINOv2 ViT-S/14** — fallback CLIP ViT-B/32 | Stage E+ |

### Source training

AdamW · lr 3e-4 (head 1e-3) · cosine schedule · batch 64 · ≤ 25 epoch ·
early stopping patience 5 trên PV-val macro-F1 · AMP bật · `channels_last` ·
`persistent_workers`.

### Fine-tuning

- (a) **linear probe** qua feature cache
- (b) **full FT** lr 1e-4 + 2 epoch warmup head

Chọn biến thể theo PD-val ở **từng budget**, và **báo cáo cả hai**. Ở budget rất nhỏ,
linear probe thường thắng — đây là một finding đáng viết.

### Recipe cho hai baseline ở Stage E+

**Foundation probe** — không train backbone:

- Model **frozen hoàn toàn**, chỉ dùng làm feature extractor. Ghi rõ trong paper là
  *zero fine-tuning*, nếu không reviewer sẽ nghi so sánh không công bằng.
- Preprocessing theo đúng spec của model (DINOv2 và ResNet **không** cùng normalization) —
  đây là lỗi im lặng dễ mắc nhất ở bước này.
- Classifier: cùng một logistic regression, cùng hyperparameter, cùng budget schedule như
  linear probe trên CNN feature. Chỉ đổi feature, giữ nguyên mọi thứ khác.
- Chạy trên **cùng 8 budget lồng nhau** để đường thứ ba so được trực tiếp.

**BN-stats adaptation** — không backprop:

- Lấy checkpoint đã train trên PV, đặt BatchNorm về chế độ cập nhật running stats, forward
  qua ảnh **PD-fit không nhãn**, rồi đóng băng lại và eval.
- Dùng **ảnh không nhãn** nên annotation cost = 0 → thuộc nhóm "không dùng nhãn target",
  xếp cạnh augmentation ở RQ2, **không** xếp cạnh fine-tuning ở RQ3.
- Báo cáo số ảnh không nhãn đã dùng và số lần forward — đó là toàn bộ chi phí.

### Seeds

`{0, 1, 2}`, dùng **cùng list** cho mọi strategy → so sánh paired, giảm variance miễn phí.
Foundation probe và BN adaptation cũng chạy đủ 3 seed (seed ảnh hưởng qua budget sampling và
khởi tạo classifier, dù backbone cố định).

### Định nghĩa cost (chốt trước khi chạy)

| Thành phần | Đại lượng đo | Nguồn |
|---|---|---|
| Compute | GPU-h wall-clock / run | logger trong train script |
| Annotation | #ảnh target có nhãn — báo cả "train" và "train + val" | config |
| Adaptation | phút fine-tune tới early stop | logger |
| Deployment | CPU latency batch=1 (median ± MAD, p95), #params, model size MB | `bench_latency.py` |

**Latency protocol:** CPU, batch 1, 224×224, `torch.no_grad()`, 50 warmup + 300 measured,
lặp 3 lần trên cùng môi trường, ghi số luồng và CPU model. Dùng **median ± MAD** vì CPU
Kaggle là tài nguyên chia sẻ.

**Bảng trade-off cuối cùng:**

```
Strategy | Arch | Target labels (train/total) | GPU-h | Acc ↑ | Macro-F1 ↑ | CPU ms (med/p95) | Params | Size
```

Không quy đổi ra tiền. Cách tính công bố trước, **không sửa sau khi thấy kết quả**.

---

## 9. Metrics và analysis plan precommit

**Primary metric:** macro-F1 (PD mất cân bằng). Kèm accuracy, balanced accuracy,
per-class F1, confusion matrix normalized.

### Analysis plan — viết vào repo trước Stage B

Kiểu *registered report*: rigor gần như miễn phí.

1. Δ được xem là **consistent** chỉ khi 95% paired-bootstrap CI của Δ **không chứa 0**
   **và** dấu của Δ giống nhau ở cả 3 seed.
2. Nếu không đạt: viết *"no consistent improvement observed"*, **không** viết
   *"X tốt hơn Y"*.
3. Báo cáo **tách biệt hai nguồn bất định**: seed variance (std trên 3 seed) và test
   sampling (bootstrap CI trên predictions).
4. 3 seeds là mức tối thiểu — ghi rõ là **limitation về statistical power**.

### Sanity reference ranges

> Các khoảng dưới đây là **reference range để phát hiện lỗi pipeline**, không phải tiêu
> chí đúng/sai. Kết quả ngoài khoảng sẽ kích hoạt kiểm tra split / mapping /
> preprocessing, nhưng không tự động bị coi là sai — hiệu năng phụ thuộc mapping,
> protocol split theo group, phiên bản dataset và pretrained weights.

| Điều kiện | Khoảng tham chiếu (accuracy) |
|---|---|
| PV in-domain | 0.95 – 0.99 |
| PD zero-shot | 0.20 – 0.50 |
| PD sau adaptation | 0.40 – 0.65 |

### Gap statement (viết thận trọng)

Hai bản khác nhau, vì paper bỏ Stage C nhưng thêm Stage E+ — **gap statement phải khớp đúng
nội dung từng bản**, không dùng lẫn.

**Bản cho paper:**

> Within the scope of the literature surveyed by the authors, we did not find a study that
> evaluates source-only training, augmentation-based adaptation, BN-statistics adaptation, and
> limited-label fine-tuning for PlantVillage→PlantDoc under a single protocol with a published
> label mapping, an audited near-duplicate analysis, multiple seeds, and a frozen
> foundation-model baseline evaluated on the same label budgets.

**Bản cho luận văn** — bỏ vế foundation, thêm vế kiến trúc/cost:

> ... under a single protocol with a published label mapping, an audited near-duplicate
> analysis, multiple seeds, multiple CNN backbones, and a joint accuracy–deployment-cost
> analysis.

> **Đã sửa 26/09:** trước đây hai câu này viết "group-aware splits". Sau khi kiểm thực
> nghiệm (§4), PV **không có** leaf-level identifier để làm grouped split, nên claim đó
> sẽ sai sự thật. Thay bằng "audited near-duplicate analysis" — điều nhóm **thực sự làm
> được** và cũng là thứ đa số paper trên cặp dataset này không báo cáo. Reviewer bắt lỗi
> overclaim nhanh hơn bắt lỗi scope hẹp.

Mọi reference 2024–2026 phải qua checklist: peer-reviewed hay preprint · dataset/protocol
có so được không · con số trích đúng setting không · link truy cập được không.
**Không** trích số cross-domain từ paper dùng split khác để so trực tiếp với kết quả nhóm.

---

## 10. Timeline có go/no-go gate

### 10.1 Timeline v4.3 (từ T2 23/11/2026 đến phản biện) — ĐANG ÁP DỤNG

Còn ~2.5 tuần đến hạn nộp (trước 12/12). Báo cáo nộp dạng **.docx** — soạn thẳng trên Word
(hoặc Google Docs rồi xuất .docx) theo template của khoa ngay từ đầu, đừng viết Markdown rồi
chuyển định dạng vào phút cuối. Nguyên tắc: **không thêm experiment mới**, chỉ chạy lại cho đúng và chạy nốt
những gì đã cam kết. Track viết chạy song song từ ngày đầu (Ch.1, Ch.2, Ch.3 không phụ thuộc số).

| Thời gian | Track thực nghiệm | Track viết | Gate |
|---|---|---|---|
| **T2 23/11 – T4 25/11** | A+B điền mapping v2 **độc lập** → chốt `class_mapping_v2.csv` · A sinh `pv_split` v3 + SHA + Kaggle version mới · B sửa code B3 (§0.3), viết `finetune_pd.py` cho Stage D, smoke test 1 epoch trên split v3 · **cả hai ký `analysis_plan.md`** | Ch.2 Related Work · Ch.3 phần dữ liệu (viết lại mục mapping) | **Gate 1 (T4 25/11): mapping v2 + split v3 + smoke pass.** Không pass đến T5 26/11 → chuyển sang phương án dự phòng 24 lớp (§0.2). *Tình trạng 22/11: mapping v2 ✅, code ✅ (dữ liệu giả); còn split v3, upload code, smoke trên Kaggle, ký analysis_plan.* |
| **T5 26/11 – CN 29/11** | B: Stage A (4 run) rồi Stage B (6 run) trên split v3, ~6.8 GPU-h, chạy liền trong 1–2 session Kaggle · chọn survivor **đúng luật** | Ch.3 phần protocol, training recipe | **Gate 2 (CN 29/11): đủ 10 run, `results.csv` + predictions PV-val** |
| **T2 30/11 – T3 01/12** | A: eval PD-test **3 lần** (baseline + 2 survivor, checkpoint PV-val cao nhất) + ghi `test_unlock_log.md` → **RQ1, RQ2** · B: B3 đã sửa: feature CNN + DINOv2, BN-adapt → **E/E+** | Ch.4 khung bảng/hình | |
| **T3 01/12 – T5 03/12** | B: probe curve 240 fit (CPU) + Stage D full FT 6 budget × 3 seed (~0.9 GPU-h) → **RQ3** · A: extract feature PD-test cho 3 đường của curve | | **T5 03/12: GPU FREEZE luận văn.** Sau mốc này không train gì nữa |
| **T6 04/12 – CN 06/12** | phân tích từ cache: bootstrap CI, paired bootstrap, McNemar, per-class F1, confusion matrix, Figures 1–4 | Ch.4 Results RQ1–RQ3 | |
| **T2 07/12 – T3 08/12** | — (không chạy GPU) | Ch.4 RQ4 (latency) · Ch.5 · Abstract · Limitations · **T3 08/12: bản .docx đầy đủ** | |
| **T4 09/12** | — | A và B đọc chéo toàn bộ báo cáo: số trong bảng/hình khớp `results.csv`, format, trích dẫn | **Gate 3: không còn số nào lệch artifact** |
| **T5 10/12** | — | **Gửi mail báo cáo .docx hoàn chỉnh cho GVHD** (hạn khoa: trước T7 12/12) | **Nộp** |
| T6 11/12 | — | ngày dự phòng nếu 10/12 trễ — **hạn cuối thực tế** | |
| 12/12 – 19/12 | — | GVHD chấm + upload. Trong thời gian này: làm slide, chuẩn bị câu hỏi phản biện (mapping, leakage, PD-test discipline, framing claim phụ 2) | |
| sau khi có tên GVPB – trước T2 28/12 | — | **chủ động liên hệ GVPB** xin lịch; phản biện online hoặc trực tiếp | **Phản biện xong trước 28/12** |

**RQ4 / Stage C trong v4.3:** cắt phần train (12 run, ~6.3 GPU-h) theo luật risk register §12
("quota/thời gian → cắt Stage C trước"). Giữ phần **zero-GPU**: latency + params + size của
ResNet-18 / EfficientNet-B0 / MobileNetV3-Small (`bench_latency.py`, CPU). Chỉ khi Gate 2 xong
sớm và quota còn > 8 GPU-h mới chạy rút gọn **2 arch × baseline × 1 seed (~1.5 GPU-h)**, và
phải chạy xong **trước 03/12**. Grad-CAM (zero-GPU, lấy từ cache) vẫn làm trong tuần 04–09/12.

**Ngân sách GPU còn lại:** A+B 6.8 · E/E+ 0.6 · D 0.9 · buffer 2.0 → **~10.3 GPU-h**, nằm
trong quota 1 tuần (~30 h).

### 10.2 Timeline gốc v4.2 (từ T7 19/09/2026) — LƯU LẠI ĐỂ ĐỐI CHIẾU, KHÔNG CÒN ÁP DỤNG

Hai track chạy **song song**: track thực nghiệm và track viết. Đây là thay đổi lớn nhất so
với v4 — v4 để trống tháng 10 cho việc viết, và đó là chỗ lãng phí duy nhất khi có deadline
tháng 11. Introduction, Related Work và Methodology **không phụ thuộc vào một con số nào**,
nên viết được ngay từ tuần sau.

| Thời gian | Track thực nghiệm | Track viết | Gate |
|---|---|---|---|
| 19–26/09 | Phase 0: mapping, dedup, split, đóng băng PD-test, smoke run | bắt đầu **Related Work** | **Gate: overlap ≥ 10 lớp, không leakage.** Không pass → dừng, sửa mapping |
| 27/09–03/10 | Stage A: 4 run screening | Related Work | **Gate: ≤ 2 survivor, khóa danh sách** |
| 04–11/10 | Stage B: 6 run confirmation, unlock PD-test 3 lần → **RQ1 + RQ2** | Methodology + mục protocol/leakage | |
| 12–19/10 | Stage D + E + **E+** → **RQ3** với 3 đường trên curve | Methodology xong | |
| **19/10** | **GPU freeze cho paper** | | sau mốc này paper không train gì nữa |
| 20/10–02/11 | phân tích từ cache: bootstrap, paired bootstrap, **Kendall tau**, dựng 3 figures | **Results + Discussion** | |
| 03–16/11 | — | draft xong → GVHD đọc → sửa → **NỘP** | **Gate: GVHD duyệt trước khi nộp** |
| 06–20/11 | Stage C: arch sweep + latency → **RQ4** (chỉ luận văn) | | chạy song song lúc chờ/sửa bản nộp |
| 17/11–10/12 | — | mở rộng thành luận văn 5 chương + Grad-CAM + appendix | |
| 11–15/12 | — | slide, rà soát, **bảo vệ** | |

Luận văn không bị ảnh hưởng: nó thừa hưởng toàn bộ nội dung paper rồi mở rộng thêm RQ4,
Grad-CAM và phần thảo luận dài hơn.

> **Luật quan trọng nhất của plan:** danh sách experiment bắt buộc khóa vào **27/09**.
> Sau đó **chỉ được cắt, không được thêm**.

### Go/no-go cho mục tiêu tháng 11

Nếu đến **27/09** Phase 0 chưa xong hoặc chưa qua gate overlap → **bỏ mục tiêu nộp tháng 11**,
nhắm deadline kế tiếp, quay về timeline v4 gốc. Tuyệt đối **không chạy Stage A trên split chưa
chốt**: làm vậy thì mọi số liệu phải chạy lại, mất nhiều hơn phần tiết kiệm được.

---

## 11. Phân công Người A / Người B

Nguyên tắc: **chia theo tầng pipeline, không chia theo chương**. Nếu chia theo chương thì
cả hai phải chờ nhau mới viết được; chia theo pipeline thì hai người chạy song song và
mỗi artifact có đúng một người chịu trách nhiệm.

### Vai trò

| | Người A — *Data & Protocol* | Người B — *Training & Benchmark* |
|---|---|---|
| Sở hữu | dataset, mapping, split, test set, luật leakage | train script, config, logger, latency bench |
| Quyền đặc biệt | **người duy nhất chạy eval PD-test** | chạy mọi thứ trên PV-val / PD-val |
| Giữ file | `class_mapping.csv`, `pv_split.csv`, `pd_test_manifest.csv`, `duplicate_report.csv`, `test_unlock_log.md` | `configs/*.yaml`, `results.csv`, `features/`, `predictions/` |

### Theo từng mốc

Với deadline tháng 11, **mỗi người gánh cả chạy và viết trong cùng một tuần**. Không còn
kiểu chạy xong hết rồi mới viết.

| Mốc | Người A | Người B |
|---|---|---|
| Phase 0 (19–26/09) | tải dataset, `dedup_check.py`, mapping review A, sinh **pv_split.csv**, đóng băng PD-test + SHA256 | dựng train script, config hash, logger GPU-h, mapping review B |
| Stage A (27/09–03/10) | assert không leakage, duyệt luật loại survivor · *viết: Related Work phần domain shift* | 4 run screening, tổng hợp PV-val · *viết: Related Work phần plant disease* |
| Stage B (04–11/10) | **eval PD-test 3 lần**, ghi unlock log · *viết: Methodology data + protocol* | 6 run confirmation · *viết: Methodology model + training* |
| Stage D+E+E+ (12–19/10) | sinh 8 budget lồng nhau, kiểm stratified + sàn 1 ảnh/lớp · *viết: mục label-budget* | extract features, **foundation probe + BN adapt**, 240 fit + 18 run full FT |
| Phân tích (20/10–02/11) | bootstrap CI, paired bootstrap, McNemar, **Kendall tau** · *viết: Results RQ1+RQ3* | confusion matrix, per-class F1, 3 figures · *viết: Results RQ2* |
| Nộp (03–16/11) | Abstract + Intro + Discussion, format theo template venue | Limitations + Reproducibility, rà số liệu khớp bảng/hình |
| Stage C (06–20/11) | rà soát cost accounting, đối chiếu annotation cost | arch sweep 12 run, latency bench 3 lần |
| Luận văn (17/11–10/12) | Ch.1, Ch.3, Ch.4 RQ1+RQ3, Ch.5 | Ch.2, Ch.4 RQ2+RQ4, Grad-CAM, appendix |

Abstract, Introduction và Discussion của paper viết chung. Ai viết mục nào thì người kia đọc
phản biện. Quy tắc cứng: **không ai tự sửa số trong bảng của người kia** — phát hiện lệch thì
báo, người sở hữu artifact sửa.

### Critical path cần để ý

Người B **không thể bắt đầu Stage A** trước khi Người A xong `pv_split.csv`. Vì vậy split
phải hoàn thành **trước 27/09**, không được để trễ. Trong lúc chờ, Người B prototype train
script trên 5% dữ liệu với split tạm — nhưng **mọi số liệu báo cáo phải chạy lại trên split
chính thức**.

### Chống single point of failure

Nhóm chỉ có 2 người, nên mất một người là mất một nửa đề tài. Ba luật bắt buộc:

1. **Không có bước nào chỉ chạy được trên máy cá nhân.** Mọi bước đều qua script + config
   trong repo, không làm tay trong notebook rồi không ghi lại.
2. Trước **19/10** (GPU freeze cho paper), mỗi người phải **chạy end-to-end pipeline của
   người kia ít nhất một lần** và ghi lại là đã chạy được. Đây cũng là một dạng
   reproducibility check.
3. Họp đồng bộ **15 phút/tuần**: cập nhật `results.csv`, quota Kaggle còn lại, và rủi ro nào
   đang gần ngưỡng trong §12. Với deadline tháng 11, tăng lên **2 lần/tuần trong tháng 10**.

Mốc khóa scope 27/09 do **cả hai cùng ký** vào `analysis_plan.md` — sau đó chỉ được cắt.

---

## 12. Risk register

| Rủi ro | Dấu hiệu phát hiện | Ứng phó |
|---|---|---|
| Overlap < 10 lớp | bảng mapping ở Phase 0 | mở approximate subset, báo cáo song song hai subset |
| ~~PD quá nhỏ cho budget 800~~ **ĐÃ XẢY RA (26/09)** | PD-fit = 1,489 → rung 800 là 54% của `all` | **đã xử lý:** thang mới `{0,27,54,108,216,432,864,all}` = 1–32 ảnh/lớp (§6) |
| ~~PV grouped split không làm được~~ **ĐÃ GIẢI QUYẾT (26/09)** | leaf ID phủ 3.6%, group max 6 ảnh | **đã xử lý:** vẫn dùng `StratifiedGroupKFold` (chi phí 0), nhưng hạ claim từ "group-aware protocol" xuống một limitation có số liệu (§4) |
| Lớp PD < 10 ảnh không stratify được | per-class count | **đã xử lý:** loại lớp < 10 ảnh; thực tế 1 lớp (`Tomato_two_spotted_spider_mites_leaf`, 2 ảnh) → 27 lớp |
| Duplicate giữa PD-pool và PD-test | `duplicate_report.csv` | gom cluster rồi rerun split, ghi số cluster bị tách |
| Augmentation không cải thiện | Stage B Δ ≈ 0 | kết quả hợp lệ; claim chính chuyển trọng tâm sang ngưỡng nhãn ở RQ3 |
| Linear probe thắng ở mọi budget | learning curve | đó là **finding**, không phải lỗi — viết thành khuyến nghị triển khai |
| Quota Kaggle hết | tracking hàng tuần | cắt Stage C xuống 2 seed trước, sau đó bỏ 1 kiến trúc |
| Latency đo nhiễu | p95 lệch lớn so median | 3 lần đo, median ± MAD, ghi CPU model + số luồng |
| PV-val và PD-test xếp hạng ngược nhau | Kendall tau thấp | không sửa; đây chính là claim phụ 2 |
| Một thành viên nghỉ/bận đột ngột | trễ mốc 2 tuần liên tiếp | luật cross-run ở §11; cắt Stage C xuống 1 kiến trúc so sánh, giữ nguyên RQ1–RQ3 |
| A và B bất đồng mapping nhiều lớp | raw agreement thấp | áp luật bảo thủ ở §4, hỏi GVHD nếu ảnh hưởng > 2 lớp |
| **Trễ mốc 19/10 (GPU freeze paper)** | Stage D/E chưa xong ngày 19/10 | **bỏ mục tiêu nộp tháng 11**, quay về timeline v4 gốc, nhắm deadline kế tiếp. Không rút ngắn phân tích để kịp |
| **Foundation probe cho kết quả áp đảo mọi strategy** | DINOv2 probe > best CNN nhiều điểm | đó là **finding mạnh**, không phải hỏng bài — đổi framing paper: "ImageNet-CNN + augmentation là hướng sai, feature tốt hơn quan trọng hơn adaptation trick" |
| Viết dồn cuối vì track viết trễ | hết tháng 10 chưa có Methodology | cắt Discussion xuống tối thiểu, giữ Results; **không** cắt mục protocol/leakage vì đó là contribution |
| **Mapping sai làm hỏng label space** — **ĐÃ XẢY RA (phát hiện 22/11)** | 8 lớp healthy PD bị loại, 3 nguồn mapping lệch nhau | mapping v2 độc lập + sinh mọi danh sách lớp từ 1 file + train lại A+B (§0.2, §10.1) — **mapping v2 + class_list đã xong 22/11; còn train lại** |
| **Notebook báo "successful" nhưng bước bên trong hỏng** — **ĐÃ XẢY RA (B3, 08/10)** | output thiếu file, log có Traceback | bỏ `|| echo`; mỗi cell kết thúc bằng `assert` file output tồn tại và có shape đúng |
| **Script âm thầm thay dữ liệu thiếu bằng dữ liệu giả** — **ĐÃ XẢY RA (bn_adapt ảnh đen)** | WARNING "images not found" | raise lỗi, không bao giờ fallback sang ảnh dummy |
| **PV-val bão hòa, không xếp hạng được strategy** — **ĐÃ XẢY RA** | mọi strategy 0.995–0.997 | đổi framing claim phụ 2 (§0.4); không coi Kendall tau 3 điểm là bằng chứng |
| Train lại A+B không xong trước CN 29/11 | Gate 2 trễ | giảm Stage B còn baseline + 1 survivor (4 run); vẫn trễ đến T3 01/12 → dùng phương án 24 lớp |
| Trễ GPU freeze T5 03/12 | Stage D/E chưa xong | bỏ đường full FT trên curve, giữ linear probe CNN + DINOv2 (đều là CPU sau khi có feature) |

---

## 13. Deliverables

### Repo

```
configs/          # một YAML mỗi run, hash đưa vào tên kết quả
src/
scripts/
  dedup_check.py        # pHash + embedding cosine trên PD
  extract_features.py   # CNN + nhánh DINOv2/CLIP (viết sẵn từ Phase 0)
  bn_adapt.py           # recompute BN stats trên PD-fit không nhãn
  probe_curve.py        # 240 fit logistic regression, sinh learning curve
  bench_latency.py
  make_figures.py
notebooks/
paper/            # draft + template venue, mở từ Phase 0
```

### Artifacts

| File | Nội dung |
|---|---|
| ~~`class_mapping.csv`~~ | ~~24 mapped (15 exact + 9 approx), 14 excluded~~ — **hủy (v4.3)**: file thực tế chỉ có 23 mapped / 15 excluded và sai (§0.2) |
| **`mapping_v2_A.csv`, `mapping_v2_B.csv`** | **bản điền độc lập của từng người — giữ nguyên, không sửa sau khi so** |
| **`class_mapping_v2.csv`** | **mapping chốt (27↔27, 21 exact + 6 approx), SHA `cd9e3cb7…`; nguồn duy nhất cho mọi danh sách lớp** |
| **`mapped_classes.txt`** | **27 lớp PV, SHA `313028f9…`; `05_make_pv_split.py` đọc file này** |
| **`mapping_agreement.md`** | **raw agreement 0.974 · kappa 0.971 · bảng bất đồng — cho Chương 3** |
| ~~`pv_split.csv` v2~~ | ~~24 lớp, 29,807 ảnh, SHA `9e07a494...`~~ — chỉ dùng nếu rơi vào phương án dự phòng |
| **`pv_split.csv` v3** | **StratifiedGroupKFold trên label space mapping v2, 36,845 ảnh, SHA `26375d94614c3c1e…`, Kaggle `mudpieman/pv-split-v3`** |
| `pv_duplicate_report.csv` | 8 ảnh byte-identical đã loại (tất cả Tomato___Late_blight) |
| `budget_manifest.csv` | số ảnh/lớp thực tế của từng rung budget |
| `pd_test_manifest.csv` + SHA256 | test set đóng băng |
| `duplicate_report.csv` | pHash/embedding cluster |
| `features/*.npy` | penultimate features (float16), **cả CNN và DINOv2/CLIP** |
| `predictions/*.parquet` | image_id, y_true, y_pred, logits |
| `results.csv` | một dòng/run: config hash, seed, metrics, GPU-h |
| `budget_curve.csv` | một dòng mỗi (đường, budget, seed, resample): macro-F1 + CI |
| `test_unlock_log.md` | mọi lần chạm PD-test |
| `analysis_plan.md` | precommit trước Stage B, cả hai ký |

### Figures

| # | Figure | Paper | Luận văn |
|---|---|---|---|
| 1 | Domain-gap bar chart (PV in-domain vs PD zero-shot) | ✔ | ✔ |
| 2 | **Label-budget curve — money figure**: linear probe / full FT / **foundation probe**, shaded 95% CI | ✔ | ✔ |
| 3 | PV-val vs PD-test ranking scatter + Kendall tau | ✔ | ✔ |
| 4 | Confusion matrix: zero-shot vs adapted | nếu đủ trang | ✔ |
| 5 | Accuracy vs CPU-latency scatter (3 kiến trúc) | — | ✔ |
| 6 | Grad-CAM qualitative | — | ✔ |

Figure 2 là hình gánh phần lớn paper: ba đường trên cùng một trục cho thấy augmentation thu
hồi được ít, nhãn target thu hồi được nhiều, và feature tốt hơn thay đổi cả đường cong.

### Hai đầu ra

| | Paper (nộp giữa 11/2026) | Báo cáo POSE/POAI (nộp trước 12/12/2026, phản biện trước 28/12) |
|---|---|---|
| Độ dài | 6–8 trang | 5 chương + appendix |
| Nội dung | RQ1, RQ2, RQ3 + E+ baselines | thêm RQ4, Grad-CAM, thảo luận dài |
| Figures | 1, 2, 3 (+4 nếu đủ trang) | 1–6 |

---

## 14. Checklist Phase 0 (19–26/09) — phần lớn xong, **mapping phải làm lại (v4.3)**

| ✓ | Việc | Ai | Ghi chú |
|---|---|---|---|
| ✅ | Tải PV (color, ảnh gốc) + PD (classification), ghi phiên bản/hash nguồn | A | PV: `abdallahalidev/plantvillage-dataset`, PD: classification variant |
| ✅ | Probe PV: đếm ảnh/lớp, thử group key, check byte-duplicate | A | 54,305/38, leaf 3.6%, 628 group trùng stem → 21 byte-trùng |
| ✅ | Probe PD: đếm ảnh/lớp, integrity, tính thang budget | A | 2,922/28 (27 sau loại <10 ảnh) |
| ✅ | pHash PV trên 3 lớp → kết luận không có near-duplicate | A | 1.00–1.01 ảnh/cluster |
| ✅ | `04_pv_leaf_id.py`: leaf ID phủ 3.6% → chốt `StratifiedGroupKFold`, hạ claim | A | 665 groups >1, max 6 ảnh |
| ❌→✅ | Điền `class_mapping.csv` **độc lập** — **thay bằng mapping v2, xong 22/11 (§4)** | A+B | **v4.3: không có file gốc của A** (cột `reviewer_A` trống trong xlsx); con số "A: 17+5, B: 8+17" không kiểm chứng được → làm lại |
| ❌ | So mapping, áp luật bảo thủ, ghi `resolution` + raw agreement | A+B | **v4.3: mapping sai (§0.2)**, csv thực tế 23 mapped / 15 excluded → làm lại |
| ✅ | Đếm per-class sau mapping, kiểm tra **gate overlap ≥ 10 lớp** | A | 24 ≥ 10 ✅ PASS |
| ✅ | Sinh `pv_split.csv` v2 (24 lớp) bằng `StratifiedGroupKFold`, loại 8 byte-trùng | A | 29,807 ảnh, 29,559 groups, split 21293/4267/4247, drift 0.021, SHA `9e07a494...` |
| ✅ | Sinh `pd_test_manifest.csv`, tính SHA256, **đóng băng** | A | 1,168 ảnh, SHA `897f21bb...` |
| ✅ | Sinh `pd_pool_split.csv` (val + fit) | A | val 263 + fit 1,489, SHA `f6c0e6bf...` |
| ✅ | Upload `pv_split.csv` v2 lên Kaggle | A | Slug: `votru/pv-split-v2` |
| ✅ | `DATA_PROVENANCE.md` cập nhật v2 | A | PV 24 lớp, 29,815→29,807, 8 dup, SHA đầy đủ |
| ✅ | Tạo `test_unlock_log.md` (header) | A | Chờ lần unlock đầu |
| ✅ | Soạn `analysis_plan.md` | A | **Chờ B ký trước 26/09** |
| ⏳ | Dựng train script + logger GPU-h + config hash | B | Chưa bắt đầu |
| ⏳ | `extract_features.py` có sẵn nhánh **DINOv2/CLIP** ngay từ đầu | B | Chưa bắt đầu |
| ⏳ | Viết `bench_latency.py`, chạy thử trên 1 model pretrained | B | Chưa bắt đầu |
| ⏳ | Smoke run: 1 epoch, 5% dữ liệu, xác nhận pipeline | B | Chưa bắt đầu |
| ⏳ | Chốt venue + tải template, biết giới hạn trang | A+B | |
| ⏳ | Mở file draft paper, dựng khung mục trống | A+B | |
| ⏳ | **Khóa danh sách experiment, cả hai ký (26/09)** | A+B | |

### Tóm tắt Phase 0 — Người A đã xong

| Artifact | Trạng thái | Chi tiết |
|---|---|---|
| `DATA_PROVENANCE.md` | ✅ v2 | PV 24 mapped, 29,815 ảnh → 29,807 (loại 8), SHA `9e07...` |
| `class_mapping.csv` | ✅ | 15 exact + 9 approx + 14 excluded, gate ≥10 PASS |
| `pv_split.csv` | ✅ v2 | 29,807 ảnh, 29,559 groups, SHA `9e07a494...`, slug `votru/pv-split-v2` |
| `pv_duplicate_report.csv` | ✅ | 8 dòng (tất cả Tomato___Late_blight) |
| `pd_test_manifest.csv` | ✅ | 1,168 ảnh, SHA `897f21bb...`, **đóng băng** |
| `pd_pool_split.csv` | ✅ | 1,752 ảnh: val 263 + fit 1,489, SHA `f6c0e6bf...` |
| `test_unlock_log.md` | ✅ | Header chờ lần unlock đầu |
| `analysis_plan.md` | ✅ (muộn) | A ký 28/11; B xác nhận qua Zalo 28/11 (ghi rõ trong file) — ký sau lần unlock PD-test |

**Việc còn lại (bản v4.2, đã lỗi thời):** Người B ký `analysis_plan.md` → Phase 0 đóng → Stage A bắt đầu 27/09.

> Ghi chú đối chiếu 22/11: slug thực tế đang được notebook dùng là `mudpieman/pv-split-v2`
> (log B3), không phải `votru/pv-split-v2` như bảng trên. Sửa lại trong `DATA_PROVENANCE.md`.

### Checklist v4.3 (23/11 – 03/12)

| ✓ | Việc | Ai | Hạn |
|---|---|---|---|
| ✅ | Quyết định: mapping v2 (27 lớp) hay phương án dự phòng 24 lớp | A+B | **xong CN 22/11 — chọn v2** |
| ✅ | Điền `mapping_v2_A.csv` / `mapping_v2_B.csv`, lưu bản gốc | A / B | xong 22/11 |
| ✅ | Xác nhận B điền mapping độc lập (A báo đã xác nhận 28/11); quy trình ghi trong Ch.2 báo cáo | A+B | 28/11 |
| ✅ | So, áp luật bảo thủ, tính raw agreement + kappa → `class_mapping_v2.csv` | A+B | xong 22/11 (kappa 0.971) |
| ✅ | Sinh danh sách lớp **từ file mapping**: `src/class_list.py` v2 + `mapped_classes.txt` (05 đọc file này) | A | xong 22/11 |
| ✅ | Xóa `notebooks/mapping_v2_B.xlsx` (bản sao y hệt `class_mapping_Bdone.xlsx` tháng 9, dễ nhầm) — đã chuyển vào Thùng rác cùng mapping v1 | A | 28/11 |
| ✅ | Upload `mapped_classes.txt` + `class_mapping_v2.csv` → dataset Kaggle `class-mapping-v2` | A | xong |
| ✅ | Sinh `pv_split.csv` v3 (chạy 05 trên Kaggle), SHA, dataset `pv-split-v3`, ghi `DATA_PROVENANCE.md` | A | xong 27/11 (trễ 2 ngày so với Gate 1) |
| ⏳ | Điền nốt `DATA_PROVENANCE.md`: slug/version PD, SHA pool ✅ 27/11 · GPU, số luồng CPU ✅ 28/11 · còn torch/CUDA version, version PlantVillage | A | CN 29/11 |
| ✅ | ~~Chạy `09_resolve_pd_paths.py`~~ — không cần: (lớp, tên file) trùng = 0, B3/A1 chạy thẳng `pd_pool_split.csv` (kiểm byte-identical pool↔test của 09 chưa chạy) | A | 27/11 |
| ✅ | Sửa B3: 8 lỗi ở §0.3; viết `finetune_pd.py` (Stage D), `eval_pd.py`, `pd_test_stats.py`, notebook B1/B2/B3/A1 mới | B (+Claude) | xong 22/11, đã chạy hết trên dữ liệu giả |
| ✅ | Nén `B_person/` (đã có `class_list.py` v2) → version mới `b-person-training`; **không** dùng `archive.zip`/`B_person.rar` cũ | A | xong 27/11 — `mudpieman/b-person-training` v2 |
| ✅ | Smoke test trên Kaggle — thay bằng chạy thẳng B1 v4.3: cell 1 pass (mapping v2, 27 lớp, SHA split khớp) | A | 27/11 |
| ✅ | **B1 Stage A** (`mudpieman/b1-stage-a-screening` v2): 4 run xong, survivors S1 + S3 (đúng luật), 3.4 GPU-h | A (thay B) | xong T6 27/11 |
| ✅ | **B2 Stage B** (`mudpieman/b2-stage-b-confirmation` v1): 6 run + 3 seed 0 từ B1 = 9 checkpoint | A (thay B) | xong T7 28/11 |
| ✅ | **Ký `analysis_plan.md`** — A ký 28/11, B xác nhận qua Zalo 28/11 (sau unlock, đã ghi trung thực); còn: B ký tay, cập nhật phần mô tả dữ liệu đầu file (vẫn ghi v4.2, 24 lớp) | A+B | 28/11 |
| ✅ | Stage A + B trên split v3 (A chạy thay B; đã báo B 28/11) | A | xong 28/11 |
| ✅ | Eval PD-test (A1: 3 config Stage B + BN-adapt + learning curve + 18 Stage D = 6 lần unlock) + `test_unlock_log.md` | A | xong 28/11 |
| ✅ | E/E+ (CNN + DINOv2 features, BN-adapt), probe curve, Stage D (`b3-stage-d-e-e-plus-v2`) | A (thay B) | xong 28/11 — **GPU freeze có thể chốt sớm** |
| ✅ | Figures 1–4 + bảng (`B4_figures_tables.ipynb`, CPU, `mudpieman/b4-figures-tables-v2`) | A | 28/11 |
| ⏳ | Mỗi người chạy end-to-end pipeline của người kia một lần (§11 luật 2) | A+B | T5 03/12 |
| ✅ | Template: dùng mẫu báo cáo TLCN HCMUTE (bản đại trà) chỉnh cho Khoa Đào tạo Tiên tiến — **kiểm tên khoa chính thức** | A | 28/11 |
| ✅ | Bản .docx đầy đủ: `report/BAOCAO_TLCN_UTE_PV_PD.docx` (51 tr.) + bản tiếng Anh `REPORT_TLCN_UTE_PV_PD_EN.docx` (52 tr.), mã dựng ở `report/thesis_src` · **còn điền** tên, MSSV, GVHD, mã môn, lời cảm ơn, kế hoạch, phân công; khai báo dùng AI nếu khoa yêu cầu | A (+Claude) | 28/11 · điền xong trước 08/12 |
| ✅ | Đối chiếu 28 tài liệu tham khảo với nguồn gốc (sửa [10] trang, [19] năm, [24]; sửa câu PlantDoc 27 lớp, PlantVillage 38 lớp, Ferentinos 99.53% → "trên 99%") | A (+Claude) | 28/11 |
| ⏳ | (Tùy chọn) per-class F1 + confusion matrix PD-test từ prediction A1 đã lưu (không unlock thêm) | A | trước 08/12 |
| ⏳ | Đọc chéo, đối chiếu mọi số với `results.csv` / `budget_curve.csv` | A+B | T4 09/12 |
| ⏳ | **Gửi mail báo cáo .docx cho GVHD** | A+B | **T5 10/12** (hạn khoa: trước T7 12/12) |
| ⏳ | Slide + chuẩn bị câu hỏi phản biện | A+B | 12–19/12 |
| ⏳ | Liên hệ GVPB xin lịch phản biện (ngay khi biết tên GVPB) | A+B | sau khi GVHD upload, trước 19/12 nếu được |
| ⏳ | **Phản biện xong** | A+B | **trước T2 28/12** |



---

## 15. Đường ra paper

> **v4.3:** mốc nộp giữa tháng 11/2026 **đã lỡ** (GPU freeze 19/10 không đạt, PD-test chưa
> được eval). Paper chuyển thành việc **sau phản biện (sau 28/12)**, dùng lại nguyên kết quả luận văn; chỉ
> cần thêm format theo template venue. Chọn venue có deadline từ tháng 01/2027 trở đi — tự kiểm
> tra deadline thật của năm đó, không tin số nhớ được. Nội dung §15 bên dưới giữ nguyên làm
> định hướng, trừ claim phụ 2 phải đổi framing theo §0.4.

### (bản gốc) Đường ra paper (nộp giữa tháng 11/2026)

### Loại paper — cần thực tế về điều này

Đây là **empirical study / benchmark paper**, không phải method paper: không thuật toán mới,
không dataset mới, không lý thuyết mới. Vì vậy CVPR/ICCV/NeurIPS/ECCV main track là **không
khả thi**, đừng mất thời gian. Nhưng loại "đo lại một hiện tượng dưới protocol chặt và chỉ ra
điều các paper trước làm sai" thì có chỗ xuất bản thật.

| Nhóm venue | Ví dụ | Ghi chú |
|---|---|---|
| Hội nghị trong nước có index | SoICT, KSE, NICS, RIVF | **Thực tế nhất.** Nhắm cái này trước. Kiểm tra lại status index của năm nộp |
| Workshop CV chuyên ngành | CVPPA, các workshop AI-for-Agriculture | Đúng chủ đề, reviewer hiểu bài toán, chấp nhận empirical study |
| Journal ứng dụng | Smart Agricultural Technology, Frontiers in Plant Science, Plant Methods, IEEE Access | Review 3–9 tháng, không kịp tháng 11 nhưng là đích sau |

> **Lưu ý về mốc tháng 11:** đây là mốc **nộp**, không phải mốc được accept. Không vòng review
> nào cho kết quả trong vài tuần. Deadline cụ thể từng năm khác nhau — phải tự kiểm tra, không
> tin số nhớ được.

### Hai thứ thực sự bán được

Không phải "chúng tôi cải thiện accuracy trên PlantDoc" — ai cũng làm được điều đó.

1. **Claim phụ 2 (Kendall tau).** Contribution mạnh nhất, gần như 0 GPU. Hệ quả thực tế: rất
   nhiều paper plant disease chọn augmentation/kiến trúc dựa trên val set cùng domain rồi
   tuyên bố phù hợp triển khai thực địa. Nếu tau thấp → đây là phát hiện phương pháp luận,
   không chỉ một bảng số.
2. **Label-budget curve.** "Cần bao nhiêu ảnh thực địa có nhãn" là câu người làm nông nghiệp
   thật sự hỏi. Trình bày dạng ngưỡng (+5/+10/+15 điểm macro-F1) thì có giá trị ứng dụng rõ.

Cả hai **không phụ thuộc kết quả có đẹp hay không** — đó là lý do plan này publishable hơn một
plan "chạy nhiều mô hình rồi báo accuracy cao nhất".

### Scope paper

**Giữ:** RQ1 domain gap · RQ2 augmentation với paired bootstrap · RQ3 label-budget curve ·
Kendall tau · BN-stats adaptation làm baseline đã công bố · foundation probe.

**Bỏ khỏi paper (để luận văn):** kiến trúc/latency trade-off (RQ4) · Grad-CAM · cặp domain thứ hai.

### Title paper phải khác title luận văn

"Evaluating and Improving..." nghe như report. Đặt claim phương pháp luận lên trước:

> How Well Does Source-Domain Validation Predict Field Performance?
> A Controlled Study of Low-Cost Adaptation for Plant Disease Classification

### Ba lỗ hổng reviewer sẽ nhắm vào

| Lỗ hổng | Mức độ | Xử lý trong plan này |
|---|---|---|
| Chỉ có CNN, không có ViT/DINOv2/CLIP | **nghiêm trọng** — paper nộp 2026–2027 mà thiếu thì bị đóng ngay | **Đã lấp**: Stage E+ foundation probe, ~0.4 GPU-h |
| Không có baseline domain adaptation đã công bố | nghiêm trọng | **Đã lấp**: BN-stats adaptation, ~0.2 GPU-h |
| Chỉ một cặp domain → không generalize | vừa | **Chưa lấp.** Để roadmap sau bảo vệ: PlantVillage apple → Plant Pathology 2020 (FGVC), cùng crop, overlap thật ở scab/rust/healthy |

### Roadmap sau bảo vệ (nếu nhắm journal)

1. Thêm cặp domain thứ hai — nếu xu hướng learning curve lặp lại, claim mạnh lên một bậc
2. Thêm ViT/DINOv2 **fine-tune** chứ không chỉ probe
3. Mở rộng từ short paper thành full paper cho journal ứng dụng

---

## 16. Ba câu nói với GVHD

> **v4.3 — cần báo GVHD ngay tuần 23/11:** (1) phát hiện lỗi mapping, đang làm lại, PD-test
> chưa bị chạm nên kết quả chính vẫn là confirmatory; (2) paper dời sau phản biện; hạn nộp báo cáo .docx là trước 12/12, nhóm định gửi 10/12; (3) RQ4 rút
> xuống phần latency zero-GPU. Ba câu bên dưới vẫn đúng về thiết kế, riêng câu 3 nói theo
> framing mới ở §0.4.

1. Ngân sách GPU khoảng **20 giờ** nhờ chỉ train nhiều trên source và cache feature cho mọi
   thí nghiệm target — nhưng **số kết quả tăng lên**, đặc biệt learning curve của RQ3.
2. Thiết kế **screening/confirmation** làm PD-test chỉ bị chạm **3 lần**, nên kết quả chính là
   *confirmatory* thật, không phải *exploratory*.
3. Đề tài có một **claim phương pháp luận không tốn thêm chi phí**: source-domain validation
   xếp hạng strategy kém chính xác cho target domain — đo bằng Kendall tau, lấy từ predictions
   đã lưu. Đây cũng là contribution chính nếu viết thành paper (§15).

