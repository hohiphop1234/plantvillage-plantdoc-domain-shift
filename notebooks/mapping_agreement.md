# Mapping agreement (PLAN §4 — số liệu cho Chương 3)

- File A: `mapping_v2_A.csv` · SHA256 `562329b191aac791964889e4fb26b73d5a6ed2f9664acfc7efed42321fdc6a39`
- File B: `mapping_v2_B.csv` · SHA256 `b4fa243e05e23d1cbefd153f38a51c8e79e54c7f7a2e16e8cf7be4edce2a20dd`

| | exact | approximate | excluded |
|---|---|---|---|
| Reviewer A | 21 | 6 | 11 |
| Reviewer B | 22 | 5 | 11 |
| **Chốt (luật bảo thủ)** | 21 | 6 | 11 |

| Chỉ số | Giá trị |
|---|---|
| Raw agreement — quyết định đầy đủ (pd_class + loại) | 0.974 (37/38) |
| Cohen's kappa — quyết định đầy đủ | 0.971 |
| Raw agreement — chỉ loại (exact/approx/excluded) | 0.974 |
| Cohen's kappa — chỉ loại | 0.954 |
| Số dòng bất đồng | 1 |
| Trong đó bất đồng về disease concept (pd_class khác nhau) | 0 |

## Các dòng bất đồng

| pv_class | A | B | Chốt |
|---|---|---|---|
| Tomato___Leaf_Mold | approximate:Tomato_mold_leaf | exact:Tomato_mold_leaf | approximate Tomato_mold_leaf |
