# PD-test unlock log

Mọi lần đánh giá trên PD-test phải ghi một dòng vào đây. CHỈ Người A được chạy.

| Ngày | Stage | Model | Lý do | Ai chạy | PD-test acc |
|---|---|---|---|---|---|
| 27/11/2026 | B | S0_baseline (3 seed) | RQ1/RQ2 confirmatory | A | acc 0.1450 · macro-F1 0.1335 (exact, TB 3 seed) |
| 27/11/2026 | B | S1_basic_aug (3 seed) | RQ1/RQ2 confirmatory | A | acc 0.2087 · macro-F1 0.1896 (exact, TB 3 seed) |
| 27/11/2026 | B | S3_field_aug (3 seed) | RQ1/RQ2 confirmatory | A | acc 0.2230 · macro-F1 0.2091 (exact, TB 3 seed) |
| 27/11/2026 | E+ | BNadapt-S0_baseline_s0 | RQ2 BN-adapt (zero label) | A | acc 0.1732 · macro-F1 0.1795 (exact) |
| 27/11/2026 | E/E+ | linear probe cnn, cnn_bn, dinov2 | RQ3 learning curve | A | xem budget_curve_*_pd_test.csv |
| 27/11/2026 | D | 18 checkpoint full FT | RQ3 full FT | A | xem budget_curve_fullft_pd_test.csv |

Ghi chú lần chạy trên (tổng **6 lần unlock**, một lần chạy notebook):
- Notebook Kaggle private `mudpieman/a1-pd-test-unlock` version 1 (scriptVersionId 374944540), chạy thành công 5135 s, GPU T4 x2.
- Ngày theo giờ UTC của Kaggle (27/11); giờ Việt Nam là rạng sáng 28/11/2026.
- Manifest SHA khớp `897f21bb…`. Input: B2 `b2-stage-b-confirmation`, B3 `b3-stage-d-e-e-plus-v2` (checkpoint nguồn S0_baseline seed 0).
- `analysis_plan.md` CHƯA được ký trước lần unlock này. Người A yêu cầu chạy.
- KHÔNG chạy lại notebook này; chạy lại = unlock thêm.
