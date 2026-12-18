# Hướng dẫn chạy notebook trên Kaggle (v4.3)

> **Cập nhật:** CN 22/11/2026, thay bản 24/09 (bản cũ có trong git/rar nếu cần đối chiếu).
> Đọc kèm `notebooks/PLAN_v4.md` §0 và `B_person/CHANGES_v4.3.md`.

Thứ tự bắt buộc: **mapping v2 → split v3 → upload code → B1 → B2 → B3 → A1**. Mỗi notebook đọc output của notebook trước,
và tự dừng nếu thiếu file, sai phiên bản mapping hoặc sai SHA. Không còn kiểu "chạy xong báo successful nhưng bên trong hỏng".

---

## 0. Việc làm ở máy local (trước khi lên Kaggle)

### 0.1 Mapping v2: A và B mỗi người điền một file riêng

File mẫu đã có sẵn: `notebooks/mapping_v2_A.csv`, `notebooks/mapping_v2_B.csv`. Tra tên lớp PD trong `notebooks/pd_classes_reference.csv`.

- Mỗi dòng là một lớp PV. Điền `pd_class` (chép đúng chính tả), `mapping_type` ∈ {`exact`, `approximate`, `excluded`} và `reason`.
- **Quy ước PlantDoc: lớp không có tên bệnh (`Apple_leaf`, `Tomato_leaf`, `grape_leaf`…) là lá khỏe.**
- Không xem file của người kia trước khi cả hai điền xong.

Gộp hai file và sinh danh sách lớp cho code:

```powershell
python notebooks\08_check_mapping.py --a notebooks\mapping_v2_A.csv --b notebooks\mapping_v2_B.csv --out-dir notebooks --write-class-list B_person\src\class_list.py
```

Kết quả: `class_mapping_v2.csv`, `mapping_agreement.md` (raw agreement và kappa cho Chương 3), `mapped_classes.txt`,
và `B_person/src/class_list.py` được ghi đè thành bản `v2`. Nếu script báo **LỖI** thì sửa file của từng reviewer (có ghi lý do) rồi chạy lại.
Nếu có hơn 2 lớp bất đồng về disease concept thì hỏi GVHD (PLAN §4).

### 0.2 Upload code

Nén cả thư mục `B_person/` (đã có `src/class_list.py` v2) rồi upload thành **version mới** của dataset `b-person-training`.
Không dùng `archive.zip` hay `B_person.rar` cũ: đó là code 25/09 còn nguyên các lỗi.

---

## 1. Dataset Kaggle

| Dataset | Nội dung | Ai attach |
|---|---|---|
| `abdallahalidev/plantvillage-dataset` | PlantVillage color | B1, B2, B3 |
| `nirmalsankalana/plantdoc-dataset` (version 7, "PlantDoc Classification dataset", 2,922 ảnh / 28 lớp) | ảnh PD | B3, A1 |
| `b-person-training` (**version mới**) | code v4.3 | tất cả |
| `pv-split-v3` (**mới**, do A tạo ở bước 2) | `pv_split.csv` theo mapping v2 | B1, B2, B3 |
| `pd-pool-split` | `pd_pool_split.csv` (hoặc `pd_pool_split_resolved.csv`, xem bước 2) | B3 |
| `class-mapping-v2` (**mới**) | `mapped_classes.txt`, `class_mapping_v2.csv` | notebook split của A |
| output notebook **private của A** `mudpieman/06c-reconstruct-pd-test-manifest` | `pd_test_manifest.csv` (SHA `897f21bb…`) | **chỉ A1** |

Kaggle giờ mount dataset ở `/kaggle/input/datasets/<owner>/<slug>/…` và output notebook ở `/kaggle/input/notebooks/<owner>/<slug>/…`.
Mỗi notebook có một khối `CFG` ở cell 1: **chỉ sửa đường dẫn ở đó**.

---

## 2. Người A: split v3 và kiểm tra ảnh trùng tên

1. Chạy `notebooks/05_make_pv_split.py` trên Kaggle, attach `class-mapping-v2` và sửa `MAPPED_CLASSES_FILE`.
   Script đọc danh sách lớp từ `mapped_classes.txt`, không còn gõ tay.
   Upload `pv_split.csv` thành dataset `pv-split-v3`. Ghi SHA256 vào `DATA_PROVENANCE.md` (kèm SHA của `mapped_classes.txt`).
2. Chạy `notebooks/09_resolve_pd_paths.py` (cần `pd_test_manifest.csv`):
   ```
   python 09_resolve_pd_paths.py --pd-root <PlantDoc> --pool pd_pool_split.csv --test pd_test_manifest.csv --out pd_pool_split_resolved.csv
   ```
   - "(lớp, tên) trùng: 0" thì không cần làm gì thêm.
   - **Đã kiểm 27/11/2026:** (lớp, tên file) trùng = **0** trong bản `nirmalsankalana/plantdoc-dataset` → B dùng thẳng `pd_pool_split.csv`.
     (Chỉ 2 tên file trùng giữa hai lớp khác nhau, không gây mơ hồ.) Phần kiểm byte-identical pool↔test của 09 chưa chạy.
   - Có trùng thì gửi `pd_pool_split_resolved.csv` cho B, dùng thay cho `pd_pool_split.csv`. Hai file đóng băng giữ nguyên SHA.
   - Nếu báo ảnh PD-pool **byte-identical** với PD-test thì đó là rò rỉ thật: ghi vào Limitations.
3. Điền nốt các ô `<điền>` trong `DATA_PROVENANCE.md`: slug/version PlantDoc, SHA `pd_pool_split.csv`, môi trường.

---

## 3. Người B: B1, B2, B3

### B1: Stage A, screening (`B_person/notebooks/B1_stage_a_screening.ipynb`)
- Sửa `CFG`: `PV_SPLIT` trỏ tới `pv-split-v3`, `PV_SPLIT_SHA256` dán từ provenance.
- Chạy 4 config với seed 0 (khoảng 2.5 GPU-h). Cell 3 áp **luật survivor đúng PLAN §5**: bỏ strategy thấp hơn baseline quá 2 điểm,
  rồi lấy 2 strategy có PV-val **cao nhất**. Bản cũ lấy 2 strategy đầu tiên theo thứ tự file, đó là lý do S1 được giữ còn S3 bị bỏ.
- Output: `results/results.csv`, `results/survivors.json`, checkpoint.

### B2: Stage B, confirmation (`B2_stage_b_confirmation.ipynb`)
- Attach **output của B1**, sửa `B1_RESULTS`.
- Tự đọc `survivors.json`, chép run seed 0 từ B1 sang, rồi chạy seed 1, 2 cho baseline + 2 survivor (6 run, khoảng 4.3 GPU-h).
- Output là **nguồn duy nhất cho 9 checkpoint Stage B**. Người A và B3 chỉ cần attach notebook này.

### B3: Stage E, E+, D (`B3_stage_d_e_e_plus.ipynb`)
- Attach output B2, PlantDoc, `pd-pool-split`. Sửa `B2_RESULTS`, `PD_POOL` (dùng bản `_resolved` nếu A gửi).
- Tự chọn checkpoint có **PV-val macro-F1 cao nhất** trong `results.csv`.
- Feature CNN và DINOv2, BN-adapt (in zero-shot PD-val trước/sau), probe curve trên **PD-val**, Stage D 6 budget × 3 seed, latency 3 kiến trúc.
- B **không** chạm PD-test. Hình trong `figures/` chỉ là bản xem trước trên PD-val.

---

## 4. Người A: A1, unlock PD-test (`B_person/notebooks/A1_pd_test_unlock.ipynb`)

- Attach: dataset riêng chứa `pd_test_manifest.csv`, PlantDoc, `b-person-training`, output **B2** và **B3**.
- Notebook kiểm SHA manifest (`897f21bb…`), rồi dừng ở cell 1 cho tới khi đặt `I_CONFIRM_UNLOCK = True`.
- Các bước:
  1. Stage B: baseline + 2 survivor × 3 seed, cộng BN-adapt → RQ1, RQ2.
  2. Feature PD-test (CNN, CNN+BN, DINOv2) + learning curve trên PD-test → RQ3.
  3. 18 checkpoint Stage D → RQ3.
  4. `pd_test_stats.py`: bootstrap CI, paired bootstrap Δ, McNemar, áp luật "consistent" đã precommit. Bước này **không chạm lại PD-test**.
  5. In sẵn các dòng cho `test_unlock_log.md` (file `results/test_unlock_lines.md`) → **chép vào log ngay**.
- **Chạy lại notebook = unlock thêm lần nữa.** Chỉ chạy lại khi bắt buộc và phải ghi log.

---

## 5. Kiểm soát GPU (ước tính cho mapping v2, PV khoảng 35k ảnh)

| Notebook | Nội dung | GPU-h |
|---|---|---|
| B1 | 4 run | ~2.5 |
| B2 | 6 run | ~4.3 |
| B3 | feature + BN + DINOv2 + Stage D 18 run | ~1.5 |
| A1 | eval + feature PD-test | ~0.3 |
| **Tổng** | | **~8.6** (+ buffer 2) |

---

## 6. Lỗi thường gặp

| Thông báo | Nguyên nhân | Sửa |
|---|---|---|
| `… là code CŨ (thiếu src/class_list.py)` | dataset code chưa lên version mới | upload lại `B_person/` |
| `class_list.py = 'v1-legacy' ≠ EXPECTED_MAPPING 'v2'` | chưa chạy 08 với `--write-class-list`, hoặc upload nhầm code | chạy 0.1 rồi upload lại. Cố ý chạy phương án dự phòng 24 lớp thì đặt `EXPECTED_MAPPING = "v1-legacy"` |
| `pv_split thiếu N lớp có trong class_list.py` | split và class_list khác phiên bản mapping | dùng `pv-split-v3` sinh từ cùng `mapped_classes.txt` |
| `N dòng manifest mơ hồ: cùng (lớp, tên file)…` | PlantDoc có ảnh trùng tên giữa `train/` và `test/` | A chạy `09_resolve_pd_paths.py`, B dùng `pd_pool_split_resolved.csv` |
| `N/M ảnh PD không tìm thấy` | `PD_ROOT` sai hoặc nhầm bản PlantDoc | điền `CFG["PD_ROOT"]` đúng thư mục bản classification |
| `SHA256 manifest … ≠ PD-test đã đóng băng` | attach nhầm manifest | dùng đúng bản `897f21bb…` |
| `B1 chạy trên pv_split khác` (trong B2) | B1 và B2 attach hai split khác nhau | chạy lại B1 với đúng split |
| `checkpoint CNN khác checkpoint B3 đã dùng` (trong A1) | attach output B2/B3 lệch phiên bản | attach đúng version notebook |
| CUDA out of memory | batch lớn trên T4 | giảm `batch_size` trong YAML (64 → 32) |

**Quy tắc vàng:** B không attach `pd_test_manifest.csv`. Mọi lần chạm PD-test đều đi qua A1 và đều có một dòng trong `test_unlock_log.md`.
