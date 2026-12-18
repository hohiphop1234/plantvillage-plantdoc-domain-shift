# PlantVillage → PlantDoc: CNN plant disease classification under domain shift

Tiểu luận chuyên ngành AI (HK1 2026–27, HCMUTE).

**Đề tài:** *Evaluating and Improving CNN-Based Plant Disease Classification Under Domain Shift: From Laboratory to Real-Field Conditions*
(Đánh giá và cải thiện phân loại bệnh cây trồng bằng CNN dưới dịch chuyển miền: từ ảnh phòng thí nghiệm đến điều kiện ngoài đồng)

Dự án đo xem một mô hình nhận diện bệnh lá học từ ảnh kiểu phòng thí nghiệm (PlantVillage) còn dùng được bao nhiêu trên ảnh ngoài đồng (PlantDoc), và so sánh các cách thích nghi chi phí thấp dưới **một protocol cố định**: class mapping 27 lớp công khai, PD-test đóng băng bằng SHA-256, nhật ký mỗi lần mở khóa tập kiểm tra, 3 seed, bootstrap và McNemar.

## Kết quả chính

| Câu hỏi | Kết quả (macro-F1 trên PD-test, exact subset) |
|---|---|
| **RQ1** Khoảng cách miền | PV-val 0.996 → PD-test **0.133** (ResNet-18 baseline) |
| **RQ2** Augmentation / BN-adapt (không dùng nhãn PD) | S3 field aug **+0.076**, S1 basic aug **+0.056** (đều *consistent improvement*); BN-adapt +0.062 (1 seed) |
| **RQ3** Ít nhãn PD | DINOv2 đóng băng + linear probe: **0.351 với 27 ảnh**, 0.719 với 1,489 ảnh — cao hơn full fine-tune ResNet-18 ở mọi mức nhãn |
| **RQ4** Chi phí CPU | MobileNetV3-Small 11.1 ms / 6.0 MB; ResNet-18 33.9 ms / 42.8 MB |
| Phương pháp luận | PV-val bão hòa, không xếp hạng được mô hình cho PD-test (Kendall τ = −0.028) |

![Domain gap](results_b4/figures/fig1_domain_gap.png)
![Label-budget curve](results_b4/figures/fig2_budget_curve_pd_test.png)

## Bắt đầu từ đâu

1. [`docs/research_flow.html`](docs/research_flow.html) — trang tóm tắt trực quan toàn bộ dự án (tải về rồi mở bằng trình duyệt).
2. [`notebooks/PLAN_v4.md`](notebooks/PLAN_v4.md) — kế hoạch, trạng thái hiện tại (§0.1), checklist, đường ra paper (§15).
3. [`report/`](report/) — báo cáo hoàn chỉnh theo mẫu HCMUTE: `BAOCAO_TLCN_UTE_PV_PD.docx/.pdf` (tiếng Việt), `REPORT_TLCN_UTE_PV_PD_EN.docx/.pdf` (tiếng Anh).

## Cấu trúc repo

| Đường dẫn | Nội dung |
|---|---|
| `analysis_plan.md` | Kế hoạch phân tích thống kê và luật kết luận |
| `test_unlock_log.md` | Nhật ký 6 lần mở khóa PD-test |
| `DATA_PROVENANCE.md` | Nguồn dữ liệu, phiên bản, SHA-256 của mọi split |
| `RUNNING_NOTEBOOKS.md` | Hướng dẫn chạy notebook trên Kaggle (thứ tự, input) |
| `notebooks/00_…09_*.py` | Phase 0: probe dữ liệu, loại trùng, split PV/PD, đóng băng PD-test, kiểm mapping |
| `notebooks/class_mapping_v2.csv` | Mapping 27 PV ↔ 27 PD (kèm file của từng người và `mapping_agreement.md`) |
| `B_person/src`, `B_person/scripts` | Code huấn luyện, trích đặc trưng, BN-adapt, probe, fine-tune, đánh giá, thống kê |
| `B_person/configs` | Cấu hình 4 chiến lược augmentation S0–S3 |
| `B_person/notebooks` | Notebook Kaggle: B0 smoke test, B1 Stage A, B2 Stage B, B3 Stage D/E/E+, A1 PD-test, B4 hình/bảng, C1 sanity check |
| `B_person/CHANGES_v4.3.md` | Các lỗi đã sửa và thay đổi khi chạy thật |
| `results_b4/` | Hình (PNG/PDF) và bảng CSV kết quả cuối |
| `report/thesis_src` | Mã dựng file báo cáo (`npm install`, rồi `python ute_assemble.py && node ute_build.js out.docx`; bản EN: `en_assemble.py`, `en_build.js`) |

## Dữ liệu

Không có ảnh trong repo. Dữ liệu lấy từ Kaggle:

- PlantVillage: `abdallahalidev/plantvillage-dataset` (biến thể `color`)
- PlantDoc: `nirmalsankalana/plantdoc-dataset` (version 7)

Các split (`pv_split.csv` v3, `pd_pool_split.csv`) và code được lưu thành Kaggle Dataset private. **Danh sách PD-test (`pd_test_manifest.csv`) không bao giờ được đưa vào repo**: chỉ Người A giữ, trong một notebook Kaggle private (SHA-256 `897f21bb…`).

## Môi trường

Kaggle Notebook, GPU T4 x2, PyTorch + torchvision (ResNet-18 `IMAGENET1K_V1`), DINOv2 ViT-S/14, scikit-learn. Toàn bộ thực nghiệm trên split v3 dùng khoảng 10.9 GPU-giờ.

## Trạng thái (12/2026)

Thực nghiệm đã xong; báo cáo bản VN và EN nằm trong `report/`. Các chỗ `[…]` trong báo cáo là thông tin cá nhân cần điền. Hạn chế và hướng phát triển: xem Chương 4–Phần kết luận của báo cáo và `PLAN_v4.md` §15.
