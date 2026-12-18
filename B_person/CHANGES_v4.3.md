# Thay đổi code v4.3 (22/11/2026)

Sửa lỗi B3 và chuẩn bị chạy lại theo mapping v2. Đọc cùng `notebooks/PLAN_v4.md` §0.

## Trước khi chạy trên Kaggle

1. Nén lại toàn bộ `B_person/` và upload thành **version mới** của dataset `b-person-training`.
   Notebook B3 mới tự dừng nếu thấy code cũ (thiếu `src/class_list.py`).
2. Chốt mapping v2 (A và B mỗi người điền một file riêng):
   ```
   python notebooks/08_check_mapping.py --make-templates --out-dir notebooks
   # A điền mapping_v2_A.csv, B điền mapping_v2_B.csv, không xem file của nhau
   python notebooks/08_check_mapping.py --a notebooks/mapping_v2_A.csv --b notebooks/mapping_v2_B.csv \
       --out-dir notebooks --write-class-list B_person/src/class_list.py
   ```
   Lệnh thứ hai sinh ra `class_mapping_v2.csv`, `mapping_agreement.md` (raw agreement và kappa cho Ch.3),
   `mapped_classes.txt` (dùng cho `05_make_pv_split.py`) và ghi đè `src/class_list.py`.
3. Người A chạy `notebooks/09_resolve_pd_paths.py` một lần để kiểm tra PlantDoc có ảnh trùng tên giữa
   `train/` và `test/` hay không. Nếu loader báo "manifest mơ hồ", dùng `pd_pool_split_resolved.csv` thay
   cho `pd_pool_split.csv`.

## Lỗi đã sửa

| File | Lỗi | Sửa |
|---|---|---|
| `src/datasets.py` | Trả về 2 giá trị trong khi extract cần 3, nên B3 crash | `return_id=True` trả `(img, y, id)`; mặc định vẫn trả 2 giá trị |
| `src/datasets.py` | Danh sách 24 lớp gõ tay, lệch với csv | Đọc từ `src/class_list.py`, file này do 08 sinh ra |
| `src/datasets.py` | Tìm ảnh PD bằng `rglob` mỗi lần không thấy, mất ~25 phút | `PDImageIndex` quét thư mục một lần; thiếu ảnh hoặc manifest mơ hồ thì báo lỗi |
| `src/engine.py` | **CutMix chưa từng được cài đặt** (S2 chạy y như S1) | Thêm `cutmix_batch`, đọc `cutmix_alpha` và `cutmix_prob` từ config |
| `src/engine.py` | `best_f1 = 0` nên nếu val F1 = 0 thì không lưu checkpoint | Khởi tạo bằng -1 |
| `scripts/train_source.py` | Config hash không đổi khi mapping đổi | Đưa mapping version và SHA của split vào hash; `results.csv` thêm cột `mapping_version` |
| `scripts/extract_features.py` | Không có `--pd-root`; nhãn PD đánh số riêng từng split; feature của EfficientNet/MobileNet thực chất là logits | Thêm `--pd-root`, `--pd-test` (chỉ A); nhãn PD 27 lớp cố định; lấy feature bằng hook trước head; lưu `_meta.csv` |
| `scripts/bn_adapt.py` | Ảnh thiếu thì thay bằng ảnh đen mà vẫn lưu checkpoint | Thiếu ảnh thì dừng; dùng `reset_running_stats` + momentum=None; `--eval-pd-val` in kết quả trước và sau |
| `scripts/probe_curve.py` | Budget không lồng nhau; budget 0 ghi 0.0; dùng `multi_class` (bị bỏ từ sklearn 1.7) | `src/budget.py` lấy mẫu lồng nhau thật; budget 0 là zero-shot PV→PD (CNN) hoặc NaN; ghi `budget_manifest` |
| `notebooks/B3_*.ipynb` | `\|\| echo` nuốt lỗi; chọn checkpoint tùy tiện | Lỗi là dừng ngay; chọn checkpoint có PV-val macro-F1 cao nhất trong `results.csv`. Bản cũ lưu ở `B3_..._OLD_v4.2.ipynb` |
| `notebooks/B1_*.ipynb` | **Luật survivor sai:** lấy 2 strategy *đầu tiên theo thứ tự config* vượt ngưỡng, không phải 2 strategy PV-val cao nhất (lý do S1 được giữ, S3 bị bỏ) | Lọc ≥ baseline − 0.02 rồi sắp theo F1 giảm dần, lấy top 2; ghi `survivors.json`. Bản cũ: `B1_..._OLD_v4.2.ipynb` |
| `notebooks/B2_*.ipynb` | Tự gõ tên survivor; seed 0 nằm ở notebook khác nên phải ghép tay | Đọc `survivors.json`, chép run seed 0 từ B1 (kiểm cùng pv_split), chạy seed 1, 2 → output B2 là nguồn duy nhất cho 9 checkpoint. Bản cũ: `B2_..._OLD_v4.2.ipynb` |

## File mới

- `src/class_list.py`: nguồn duy nhất cho danh sách lớp. Bản hiện tại là `v1-legacy` (24 lớp đã train) để checkpoint cũ vẫn load được.
- `src/pd_eval.py`: metric zero-shot PV→PD trên 3 tập con all / mapped / exact.
- `src/budget.py`: lấy mẫu budget lồng nhau.
- `scripts/finetune_pd.py`: Stage D (full fine-tune trên PD-fit theo budget), dùng cùng tập ảnh với probe curve.
- `scripts/eval_pd.py`: **dành cho Người A** để eval PD-test. Tự kiểm SHA của manifest và in sẵn dòng cho `test_unlock_log.md`.
- `scripts/pd_test_stats.py`: RQ1/RQ2 từ prediction PD-test đã lưu (bootstrap CI, paired-bootstrap Δ, McNemar, luật "consistent" precommit; dưới 3 seed thì chỉ mô tả). Không chạm lại PD-test.
- `notebooks/A1_pd_test_unlock.ipynb`: **chỉ Người A**. Kiểm SHA manifest, cần `I_CONFIRM_UNLOCK = True`; eval Stage B + BN-adapt, feature + learning curve PD-test, Stage D, thống kê, in dòng cho `test_unlock_log.md`.
- `notebooks/08_check_mapping.py`, `notebooks/09_resolve_pd_paths.py`: chỉ dùng thư viện chuẩn, chạy được ở máy local.

## Đã kiểm thử (local, CPU, dữ liệu giả có cấu trúc giống PV/PD)

train_source với CutMix → extract CNN → BN-adapt → extract cnn_bn → probe_curve → finetune_pd (budget 27 và all)
→ eval_pd (head PV và head PD) → phát hiện và phân giải ảnh trùng tên → class_list v2.

Chạy nguyên notebook (thay đường dẫn Kaggle bằng thư mục local): **B1 → B2 → B3 (gồm DINOv2) → A1** đều chạy hết, không lỗi.
A1 với manifest giả cho thấy chặn SHA hoạt động đúng (dừng khi manifest khác bản đóng băng).

Phần **chưa chạy thử**: GPU thật, dữ liệu thật và cell latency của B3.

## Chạy thật trên Kaggle (27/11/2026)

| Notebook | Kết quả |
|---|---|
| B1 (`mudpieman/b1-stage-a-screening` v2) | ✅ 12,376 s, GPU T4 x2. Cell 1 pass (mapping v2, 27 lớp, SHA split `26375d94…`). PV-val macro-F1 seed 0: S0 .9971 · S1 .9964 · S3 .9963 · S2 .9958. CutMix chạy thật (191/412 batch). `survivors.json` = S1_basic_aug, S3_field_aug — đúng luật mới (top 2 theo F1). |
| B2 (`mudpieman/b2-stage-b-confirmation` v1) | ⏳ đang chạy. Cell 1–2 pass: đọc `survivors.json`, kiểm mapping + SHA split khớp B1, chép 3 checkpoint seed 0. |

Thời gian mỗi run (T4): S0 25 phút · S1 47 · S2 55 · S3 78 — aug nặng chậm hơn baseline 2–3 lần (nhiều khả năng do augment trên CPU; chưa đo).

---

# Thay đổi khi chạy thật trên Kaggle (27–28/11/2026)

| File | Thay đổi | Lý do |
|---|---|---|
| `notebooks/B3_stage_d_e_e_plus.ipynb` | `PD_ROOT` điền thẳng `/kaggle/input/datasets/nirmalsankalana/plantdoc-dataset` | tránh tự dò nhầm thư mục |
| `notebooks/A1_pd_test_unlock.ipynb` | `PD_TEST` → output notebook private `mudpieman/06c-reconstruct-pd-test-manifest`; `PD_ROOT` điền thẳng; `B3_OUTPUT` → `b3-stage-d-e-e-plus-v2` | manifest gốc bị mất và đã dựng lại (SHA khớp, xem `DATA_PROVENANCE.md`); B3 chạy trong notebook mới vì import vào notebook cũ bị treo |
| `notebooks/B4_figures_tables.ipynb` (**mới**, thay `B4_gpu_freeze_figures.ipynb`) | đọc output A1 + B2 + B3-v2, vẽ Figure 1 (domain gap), 2 (budget curve PD-test), 3 (PV-val vs PD-test, Kendall τ), 4 (RQ2 Δ + CI), bảng 1–6 | B4 cũ đọc file không còn tồn tại (`results/budget_curve_cnn.csv`) và chỉ vẽ PV-val |

Notebook đã chạy (đều private, `mudpieman/…`): `b2-stage-b-confirmation` v1 · `b3-stage-d-e-e-plus-v2` v1 ·
`a1-pd-test-unlock` v1 (**không chạy lại** — chạy lại = unlock thêm) · `b4-figures-tables-v2` (bản `b4-figures-tables` v1 lỗi bố cục Figure 1/4, bỏ).

Ghi chú vận hành:
- Các script con không `flush` stdout nên log Kaggle chỉ hiện khi script kết thúc. `probe_curve.py` mất ~30 phút/tag
  (210 lần LogisticRegression trên CPU), nhìn như treo nhưng không phải.
- `06_freeze_pd_test.py` dùng `rglob` không sắp xếp nên chạy lại cho split khác. Nên đổi sang `sorted(rglob)`
  (chưa sửa để giữ nguyên script đã sinh PD-test; ghi vào Limitations/Reproducibility).
- **Mới: `notebooks/C1_pdval_sanity.ipynb`** (Kaggle `mudpieman/c1-pdval-sanity`, CPU, chỉ PD-val): kiểm vì sao PD thấp hơn reference range 0.20–0.50 của `analysis_plan` §1 (head PV, map PV→PD, nhãn meta, ảnh, phân bố dự đoán, confusion). Kết quả: không có lỗi pipeline.
