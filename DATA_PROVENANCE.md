# Data provenance

Ghi lại chính xác nguồn dữ liệu đã dùng. Bắt buộc cho phần reproducibility —
PlantVillage và PlantDoc có nhiều bản mirror khác nhau, không ghi thì không ai
tái lập được, kể cả chính nhóm sau vài tháng.

Điền ngay khi attach dataset, đừng để cuối kỳ mới nhớ lại.

## PlantVillage (source domain)

| | |
|---|---|
| Kaggle dataset slug | `abdallahalidev/plantvillage-dataset` |
| URL | https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset |
| Phiên bản / version number | `<điền: Kaggle hiện version ở sidebar>` |
| Ngày attach | `<điền>` |
| Biến thể dùng | color (KHÔNG dùng grayscale / segmented) |
| Số lớp ban đầu | **38** |
| Tổng ảnh ban đầu | **54,305** |
| Mapped classes | **24 lớp** (xem class_mapping.csv, resolution: 15 exact + 9 approximate) |
| Excluded classes | **14 lớp** (PD không có tương ứng: blueberry, cherry, grape healthy, orange, peach, potato healthy, raspberry, soybean, strawberry healthy, tomato healthy, tomato spider mites, tomato target spot, apple black rot) |
| Tổng ảnh sau mapping | **29,815** |
| Group key trích được? | **CÓ, một phần.** `leaf_key` = phần sau `___`, bỏ hậu tố ` copy*` và ` Day <n>`. Phủ **1,950/54,305 ảnh (3.6%)**, chỉ 3 lớp Tomato (Late_blight 52%, healthy 37%, Bacterial_spot 17%); 35 lớp còn lại 0%. |
| Group > 1 ảnh | 665 group · lớn nhất **6 ảnh** · 1,528 ảnh (2.8%) nằm trong group > 1 |
| Ảnh trùng byte-for-byte | **8** (phát hiện bằng MD5 trong các group > 1; đã loại) |

### Split PV — v3, 27 mapped classes (ĐANG DÙNG từ 27/11/2026)

| | |
|---|---|
| Script | `notebooks/05_make_pv_split.py` (đọc `mapped_classes.txt` từ dataset `mudpieman/class-mapping-v2`) |
| Kaggle notebook | `mudpieman/05-make-pv-split` (chạy CPU, 227 s, 23/11/2026) |
| SHA256 `mapped_classes.txt` | `313028f97763a44a4faabbc3dfe4fe56325c82452b12c9c873c2b0b234532028` (27 lớp) |
| Phương pháp | như v2: `StratifiedGroupKFold(groups=leaf_key)`, SEED **42** |
| Ảnh đầu vào | **36,866** ảnh · 27 lớp |
| Ảnh trùng byte-for-byte | **21** (đã loại, `pv_duplicate_report.csv` 21 dòng) |
| Ảnh sau khi loại | **36,845** · **36,577 group** |
| train / val / test | **26,318 (71.4%) / 5,267 (14.3%) / 5,260 (14.3%)** |
| Lệch stratify tối đa | **0.019** (lớp `Corn_(maize)___Northern_Leaf_Blight`) — ngưỡng < 0.08 |
| Assert đã pass | không group nào xuyên split; mọi ảnh đã gán split |
| SHA256 `pv_split.csv` | `26375d94614c3c1eb8a5d8c7f9d2481d68d06cc87c76038cedc029427cf4face` |
| Kaggle Dataset (output) | `mudpieman/pv-split-v3` (private, tạo 27/11/2026) |
| Code đi kèm | `mudpieman/b-person-training` **version 2** (v4.3, `class_list.py` = v2) |

### Split PV (v2, 24 mapped classes) — KHÔNG CÒN DÙNG, giữ để đối chiếu

| | |
|---|---|
| Script | `notebooks/05_make_pv_split.py` (MAPPED_CLASSES = 24 lớp) |
| Phương pháp | `StratifiedGroupKFold(groups=leaf_key)`, `n_splits=7` → test, rồi `n_splits=6` → val |
| SEED | **42** |
| Ảnh sau khi loại 8 trùng byte | **29,807** · **29,559 group** |
| train / val / test | **21,293 (71.4%) / 4,267 (14.3%) / 4,247 (14.2%)** |
| Lớp stratify | **23 lớp** |
| Lệch stratify tối đa | **0.021** (lớp `Tomato___Tomato_mosaic_virus`) — ngưỡng chấp nhận < 0.08 |
| Assert đã pass | không group nào xuyên train/val, train/test, val/test; mọi ảnh đã gán split |
| SHA256 `pv_split.csv` | `9e07a494f6654cee7456286e000b44cbe12d99edce680104faa2caef73143e0d` |
| Kaggle Dataset slug (output) | `votru/pv-split-v2` |

Ghi chú:
- Tỉ lệ là 71.4/14.3/14.2 chứ không phải đúng 70/15/15: `StratifiedGroupKFold` chỉ chia
  được `1/n_splits`, nên 1/7 = 14.3%. Lệch dưới 1%, không đáng viết greedy assignment riêng.
- Bản PlantVillage này **không** chứa ảnh đã augment sẵn.
- 14 lớp excluded do PD không có tương ứng hoặc không đủ ảnh (< 10 trong PD).

## PlantDoc (target domain)

| | |
|---|---|
| Kaggle dataset slug | `nirmalsankalana/plantdoc-dataset` (tiêu đề "PlantDoc Classification dataset", 951.58 MB) |
| URL | https://www.kaggle.com/datasets/nirmalsankalana/plantdoc-dataset |
| Phiên bản / version number | **7** (dataset không cập nhật từ ~2024; xác nhận lại 27/11/2026: cùng tên, kích thước, file `file_renamer.py`/`folder_renamer.py` như notebook probe gốc `mudpieman/notebooke732ec3bcd`) |
| Ngày attach | ~19/09/2026 (probe) |
| Mount Kaggle hiện tại | `/kaggle/input/datasets/nirmalsankalana/plantdoc-dataset` (thư mục con `train/`, `test/`) |
| Tên file | (lớp, tên file) duy nhất: **0 trùng**; chỉ 2 tên trùng giữa hai lớp khác nhau |
| Biến thể dùng | classification (ảnh đã crop theo lớp) |
| Có train/test chia sẵn? | **CÓ — thư mục `train/` và `test/`. KHÔNG dùng.** Gộp cả hai rồi tự split lại. |
| Số lớp tìm thấy | **28** |
| Tổng ảnh | **2,922** |
| Ảnh loại (lỗi + < 64px) | **0** |
| Kích thước ảnh | median 640×561 · nhỏ nhất 115×69 (khác hẳn PV: mọi ảnh 256×256) |
| Lớp bị loại | **1** — `Tomato_two_spotted_spider_mites_leaf` (**2 ảnh**, < 10 nên không stratify được) |
| Label space thực tế | **27 lớp · 2,920 ảnh** |

### Split PD (đã đóng băng)

| | |
|---|---|
| PD-test | **1,168 ảnh** (40%) — **ĐÓNG BĂNG, chỉ Người A được đánh giá** |
| PD-val | **263 ảnh** (9%) |
| PD-fit | **1,489 ảnh** (51%) — dùng cho training/tuning |
| PD-test min/class | **17 ảnh** |
| PD-val min/class | **4 ảnh** |
| PD-fit min/class | **21 ảnh** |
| SHA256 `pd_test_manifest.csv` | `897f21bbdd70079365c2cdbf485f480527b1e262e2fe7ace7125c02b7d99d028` |
| SHA256 `pd_pool_split.csv` | `f6c0e6bfe8849a7c5a8432862714f45c1065fd7699da2c79851183dfd86aba23` (file trong dataset `mudpieman/pd-pool-split`; 263 PD-val + 1,489 PD-fit) |
| Vị trí `pd_test_manifest.csv` | output notebook **private** `mudpieman/06c-reconstruct-pd-test-manifest` |

**Sự cố 27/11/2026 — manifest gốc bị mất, đã dựng lại chính xác.** 06 chạy trong phiên nháp nên file gốc
không còn. Chạy lại 06 (`mudpieman/06-rerun-freeze-pd-test`) cho split **khác** (manifest `b71c0fb2…`,
pool `8b017fe2…`) vì danh sách `rglob` không sắp xếp → thứ tự đổi → **BỎ, không dùng output đó**.
Dựng lại bằng phép bù: PD-test = 2,920 ảnh − 1,752 ảnh trong `pd_pool_split.csv` gốc (khóa lớp + tên file),
ghi theo đúng định dạng 06 → SHA **khớp `897f21bb…`** (1,168 ảnh, 27 lớp, min 17/lớp). PD-test không đổi.
Bài học: 06 nên `sorted(rglob)` để tái lập được; ghi vào Limitations/Reproducibility.

## Pretrained weights

| Model | Nguồn | Ghi chú |
|---|---|---|
| ResNet-18 | torchvision `IMAGENET1K_V1` | ghi rõ V1 hay V2 |
| EfficientNet-B0 | torchvision `IMAGENET1K_V1` | chỉ dùng ở Stage C |
| MobileNetV3-Small | torchvision `IMAGENET1K_V1` | chỉ dùng ở Stage C |
| DINOv2 ViT-S/14 | `<torch.hub hoặc timm>` | Stage E+, frozen |

## Môi trường

| | |
|---|---|
| Nền tảng | Kaggle Notebook |
| GPU | Kaggle **T4 x2** (B1, B2, B3-v2, A1; 27–28/11/2026) |
| torch version | `<điền>` |
| CUDA | `<điền>` |
| CPU (cho latency bench) | CPU Kaggle trong session GPU T4 x2 (`cpu_model` chỉ ghi `x86_64`) |
| Số luồng CPU khi bench | **2** (`torch.get_num_threads()`, từ `latency.csv` B3-v2) |

## Class mapping

**v2 (đang dùng, chốt 22/11/2026):** `notebooks/class_mapping_v2.csv` (SHA `cd9e3cb7a654505fdcc9035a23d27ce9887cbe5f31e907ac0bb8d87079074081`) ·
27 PV ↔ 27 PD, 1:1 · 21 exact + 6 approximate + 11 excluded · kappa 0.971 (`notebooks/mapping_agreement.md`) ·
Kaggle `mudpieman/class-mapping-v2`. Bảng v1 dưới đây đã hủy (PLAN §0.2).

| | |
|---|---|
| File | `class_mapping.csv` |
| Tổng PV classes | 38 |
| Tổng PD classes | 28 (27 sau khi loại spider mites) |
| Mapped (resolution) | **24 pv_class → pd_class** (15 exact + 9 approximate) |
| Excluded | **14 pv_class** (không có tương ứng PD) |
| Gate | 24 >= 10 ✅ PASS |
| SHA256 `class_mapping.csv` | `<điền>` |
