const fs = require("fs");
const { D, P, PN, B, N, H1, H2, H3, table, capT, note } = require("./lib");
const { Paragraph, TextRun, AlignmentType } = D;

const ch5 = [
  H1("CHƯƠNG 5. THẢO LUẬN, KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN"),
  H2("5.1. Trả lời các câu hỏi nghiên cứu"),
  capT("**Bảng 5.1.** Tóm tắt câu trả lời cho các câu hỏi nghiên cứu"),
  table(["RQ", "Câu trả lời", "Con số chính"], [
    ["RQ1", "Khoảng cách miền rất lớn", "PV-val 0.996 → PD-test 0.133 (baseline)"],
    ["RQ2", "Augmentation cải thiện nhất quán nhưng nhỏ; BN-adapt tương đương nhưng mới 1 seed", "S3 +0.076, S1 +0.056 (consistent); BN-adapt +0.062"],
    ["Phương pháp luận", "PV-val bão hòa, không xếp hạng được mô hình cho miền đích", "Kendall τ = −0.028 (p = 0.92)"],
    ["RQ3", "Foundation model đóng băng + ít nhãn vượt trội mọi đường CNN", "DINOv2: 0.351 với 27 nhãn, 0.719 với 1,489 nhãn"],
    ["RQ4", "MobileNetV3-Small rẻ nhất khi suy luận", "11.1 ms, 6.0 MB (chưa có độ chính xác trên PD)"],
  ], [1.6, 3.6, 3.4], { numCols: false }),
  H2("5.2. Thảo luận"),
  H3("5.2.1. Vì sao augmentation chỉ giúp được ít"),
  P("Augmentation biến đổi một ảnh *một lá trên nền phẳng* thành các biến thể của chính nó: xoay, mờ, đổi màu, che một phần. Ảnh PlantDoc khác ở những điểm mà các phép biến đổi này không tạo ra được: nền có cỏ, đất, tay người, nhiều lá chồng lên nhau, và tỉ lệ vùng bệnh trên ảnh nhỏ hơn nhiều. Phân tích lỗi (Mục 4.7) cho thấy mô hình thường nhận đúng loài cây nhưng sai bệnh. Điều này gợi ý rằng đặc trưng phân biệt bệnh học từ PlantVillage gắn với điều kiện chụp, chứ không chỉ với triệu chứng. Augmentation hướng thực địa (S3) giúp nhiều hơn augmentation cơ bản (S1), đúng hướng kỳ vọng. Tuy vậy, cả hai chỉ lấy lại dưới 10% khoảng cách."),
  H3("5.2.2. Vì sao foundation model đóng băng thắng"),
  P("DINOv2 được tiền huấn luyện tự giám sát trên tập ảnh đa dạng, nên đặc trưng của nó không bị \"khớp\" vào phong cách ảnh của PlantVillage. Ngược lại, ResNet-18 sau khi huấn luyện trên PlantVillage đã chuyên biệt hóa đặc trưng cho nền phẳng và lá tách rời. Đây là đúng loại méo đặc trưng mà Kumar và cộng sự mô tả [28]. Kết quả 27 nhãn của DINOv2 (0.351) vượt cả full fine-tuning CNN với 216 nhãn (0.328). Hàm ý thực tế: với ngân sách gán nhãn nhỏ, đổi backbone hiệu quả hơn nhiều so với tinh chỉnh augmentation trên miền nguồn."),
  H3("5.2.3. Hệ quả cho việc chọn mô hình"),
  P("Kendall τ gần 0 và việc PV-val bão hòa cho thấy validation của miền nguồn không đủ để chọn mô hình khi có dịch chuyển miền. Một quy trình thực tế nên dành một tập validation nhỏ từ miền đích (như PD-val 263 ảnh trong tiểu luận). Tập này dùng để chọn checkpoint và chiến lược. Tập kiểm tra đích vẫn phải giữ riêng để đánh giá cuối."),
  H3("5.2.4. Khuyến nghị cho triển khai"),
  B("Không dùng độ chính xác trên PlantVillage làm bằng chứng cho hiệu năng ngoài đồng; con số này có thể cao gấp 7 lần thực tế."),
  B("Khi chưa có nhãn ngoài đồng, BN-adapt trên ảnh không nhãn là bước rẻ và có ích (+0.06 macro-F1 trong một seed). Kết quả này cần được xác nhận thêm."),
  B("Khi có thể gán nhãn vài chục ảnh, dùng đặc trưng foundation model đóng băng kèm một bộ phân loại tuyến tính trước khi nghĩ đến fine-tune CNN."),
  B("Với thiết bị yếu, MobileNetV3-Small cho latency thấp nhất, nhưng độ chính xác của nó trên ảnh thực địa chưa được đo trong tiểu luận này."),
  H2("5.3. Hạn chế"),
  N("**Một cặp miền:** PlantDoc là proxy cho điều kiện thực địa và chỉ có 2,920 ảnh; kết luận có thể không tổng quát sang cây trồng hay vùng địa lý khác.", "num2"),
  N("**Sức mạnh thống kê:** 3 seed là mức tối thiểu. BN-adapt mới chạy 1 seed nên chỉ mang tính mô tả. PD-val nhỏ (ít nhất 4 ảnh/lớp).", "num2"),
  N("**Kết quả thấp hơn kỳ vọng:** zero-shot thấp hơn khoảng tham chiếu 0.20–0.50 trong kế hoạch, và thấp hơn mức 34.55% của một báo cáo tham khảo [24]. Kiểm tra pipeline không phát hiện lỗi, nhưng mức chênh này chưa được giải thích đầy đủ.", "num2"),
  N("**Rò rỉ trong PlantVillage:** khóa nhóm lá chỉ phủ 3.6% ảnh, nên không loại trừ được nhiều ảnh của cùng một lá nằm ở các tập khác nhau. Điều này có thể làm PV-val cao hơn thực tế một chút, nhưng không ảnh hưởng các kết luận đo trên PlantDoc.", "num2"),
  N("**Chưa kiểm tra trùng ảnh giữa pool PlantDoc và PD-test** (so trùng byte và near-duplicate). Do PlantDoc thu thập từ web, khả năng có ảnh gần trùng giữa các tập không bằng 0.", "num2"),
  N("**Kỷ luật quy trình:** `analysis_plan.md` được ký sau lần mở khóa PD-test, dù các luật thống kê đã có từ trước. Manifest PD-test từng bị mất và được dựng lại (SHA khớp); script tạo split dùng `rglob` không sắp xếp nên không tái lập được nếu chạy lại.", "num2"),
  N("**Phạm vi RQ4:** phần huấn luyện EfficientNet-B0 và MobileNetV3-Small bị cắt; chỉ có chi phí suy luận. Chưa có per-class F1 và Grad-CAM trên PD-test.", "num2"),
  H2("5.4. Hướng phát triển"),
  B("Mở rộng sang một cặp miền thứ hai, ví dụ PlantVillage (táo) → Plant Pathology 2020 (FGVC), để kiểm tra tính tổng quát."),
  B("Chạy BN-adapt và các chiến lược thích nghi không nhãn khác (DANN [12], self-training) đủ 3 seed."),
  B("Chọn checkpoint theo PD-val thay vì PV-val và so sánh trực tiếp hai cách chọn."),
  B("Fine-tune nhẹ foundation model (chỉ vài tầng cuối hoặc dùng adapter) với ít nhãn."),
  B("Hoàn thành Stage C (EfficientNet-B0, MobileNetV3-Small) để có trade-off độ chính xác – chi phí đầy đủ."),
  B("Phân tích per-class F1, confusion matrix và Grad-CAM trên PD-test từ các dự đoán đã lưu, không cần mở khóa thêm."),
  H2("5.5. Kết luận"),
  P("Dưới một protocol PlantVillage → PlantDoc cố định, có class mapping công khai, PD-test đóng băng và nhật ký mở khóa, tiểu luận cho thấy CNN gần hoàn hảo trên ảnh kiểu phòng thí nghiệm mất phần lớn hiệu năng trên ảnh thực địa (0.996 → 0.133 macro-F1). Các chiến lược không dùng nhãn đích (augmentation, BN-adapt) cải thiện nhất quán nhưng nhỏ. Trong khi đó, một lượng rất nhỏ nhãn đích kết hợp với đặc trưng foundation model đóng băng mang lại phần lớn mức cải thiện: 27 ảnh có nhãn đã đủ đạt 0.351, và toàn bộ 1,489 ảnh đạt 0.719. Tiểu luận cũng cho thấy validation trên miền nguồn không đủ để chọn mô hình khi có dịch chuyển miền."),
];

const refsList = [
  "D. P. Hughes and M. Salathé, \"An open access repository of images on plant health to enable the development of mobile disease diagnostics,\" arXiv:1511.08060, 2015.",
  "S. P. Mohanty, D. P. Hughes, and M. Salathé, \"Using deep learning for image-based plant disease detection,\" Frontiers in Plant Science, vol. 7, art. 1419, 2016.",
  "D. Singh, N. Jain, P. Jain, P. Kayal, S. Kumawat, and N. Batra, \"PlantDoc: A dataset for visual plant disease detection,\" in Proc. 7th ACM IKDD CoDS and 25th COMAD, 2020, pp. 249–253. arXiv:1911.10317.",
  "K. P. Ferentinos, \"Deep learning models for plant disease detection and diagnosis,\" Computers and Electronics in Agriculture, vol. 145, pp. 311–318, 2018.",
  "J. G. A. Barbedo, \"Factors influencing the use of deep learning for plant disease recognition,\" Biosystems Engineering, vol. 172, pp. 84–91, 2018.",
  "K. He, X. Zhang, S. Ren, and J. Sun, \"Deep residual learning for image recognition,\" in Proc. IEEE CVPR, 2016, pp. 770–778.",
  "M. Tan and Q. V. Le, \"EfficientNet: Rethinking model scaling for convolutional neural networks,\" in Proc. ICML, 2019, pp. 6105–6114.",
  "A. Howard et al., \"Searching for MobileNetV3,\" in Proc. IEEE/CVF ICCV, 2019, pp. 1314–1324.",
  "J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li, and L. Fei-Fei, \"ImageNet: A large-scale hierarchical image database,\" in Proc. IEEE CVPR, 2009, pp. 248–255.",
  "S. Kornblith, J. Shlens, and Q. V. Le, \"Do better ImageNet models transfer better?\" in Proc. IEEE/CVF CVPR, 2019, pp. 2656–2666.",
  "S. Ben-David, J. Blitzer, K. Crammer, A. Kulesza, F. Pereira, and J. W. Vaughan, \"A theory of learning from different domains,\" Machine Learning, vol. 79, pp. 151–175, 2010.",
  "Y. Ganin and V. Lempitsky, \"Unsupervised domain adaptation by backpropagation,\" in Proc. ICML, 2015, pp. 1180–1189.",
  "Y. Li, N. Wang, J. Shi, X. Hou, and J. Liu, \"Adaptive batch normalization for practical domain adaptation,\" Pattern Recognition, vol. 80, pp. 109–117, 2018.",
  "H. Zhang, M. Cisse, Y. N. Dauphin, and D. Lopez-Paz, \"mixup: Beyond empirical risk minimization,\" in Proc. ICLR, 2018.",
  "S. Yun, D. Han, S. J. Oh, S. Chun, J. Choe, and Y. Yoo, \"CutMix: Regularization strategy to train strong classifiers with localizable features,\" in Proc. IEEE/CVF ICCV, 2019, pp. 6023–6032.",
  "M. Oquab et al., \"DINOv2: Learning robust visual features without supervision,\" Transactions on Machine Learning Research, 2024. arXiv:2304.07193.",
  "P. W. Koh et al., \"WILDS: A benchmark of in-the-wild distribution shifts,\" in Proc. ICML, 2021, pp. 5637–5664.",
  "I. Gulrajani and D. Lopez-Paz, \"In search of lost domain generalization,\" in Proc. ICLR, 2021.",
  "B. Efron and R. J. Tibshirani, An Introduction to the Bootstrap. Chapman & Hall/CRC, 1994.",
  "Q. McNemar, \"Note on the sampling error of the difference between correlated proportions or percentages,\" Psychometrika, vol. 12, no. 2, pp. 153–157, 1947.",
  "T. G. Dietterich, \"Approximate statistical tests for comparing supervised classification learning algorithms,\" Neural Computation, vol. 10, no. 7, pp. 1895–1923, 1998.",
  "M. G. Kendall, \"A new measure of rank correlation,\" Biometrika, vol. 30, no. 1/2, pp. 81–93, 1938.",
  "J. Cohen, \"A coefficient of agreement for nominal scales,\" Educational and Psychological Measurement, vol. 20, no. 1, pp. 37–46, 1960.",
  "M. Goel, \"Using transfer learning to adapt MobileNet for general plant disease detection on irregular images,\" Stanford University, CS231N project report (không ghi năm). [Online]. Available: https://cs231n.stanford.edu/papers/text_file_840487688-CS_231N_Project_Final_Writeup.pdf",
  "F. Pedregosa et al., \"Scikit-learn: Machine learning in Python,\" Journal of Machine Learning Research, vol. 12, pp. 2825–2830, 2011.",
  "A. Paszke et al., \"PyTorch: An imperative style, high-performance deep learning library,\" in Proc. NeurIPS, 2019.",
  "Z. Zhong, L. Zheng, G. Kang, S. Li, and Y. Yang, \"Random erasing data augmentation,\" in Proc. AAAI, 2020, pp. 13001–13008.",
  "A. Kumar, A. Raghunathan, R. Jones, T. Ma, and P. Liang, \"Fine-tuning can distort pretrained features and underperform out-of-distribution,\" in Proc. ICLR, 2022.",
];
const refs = [H1("TÀI LIỆU THAM KHẢO"),
  ...refsList.map((r, i) => new Paragraph({ alignment: AlignmentType.LEFT, spacing: { after: 100 }, indent: { left: 567, hanging: 567 },
    children: [new TextRun({ text: `[${i + 1}]\t${r}`, font: "Times New Roman", size: 24 })] }))];

// Appendix A: mapping
const csv = fs.readFileSync("C:/Users/votru/tlcn-domain-shift/notebooks/class_mapping_v2.csv", "utf-8").trim().split(/\r?\n/);
function parseCSV(line) { const out = []; let cur = "", q = false; for (const ch of line) { if (ch === '"') q = !q; else if (ch === "," && !q) { out.push(cur); cur = ""; } else cur += ch; } out.push(cur); return out; }
const hdr = parseCSV(csv[0]); const idx = k => hdr.indexOf(k);
const rows = csv.slice(1).map(parseCSV).filter(r => r[idx("resolution")] !== "excluded")
  .map(r => [r[idx("pv_class")], r[idx("pd_class")], r[idx("resolution")], r[idx("n_pv")], r[idx("n_pd")]]);
const excl = csv.slice(1).map(parseCSV).filter(r => r[idx("resolution")] === "excluded").map(r => r[idx("pv_class")]);

const appendix = [
  H1("PHỤ LỤC A. CLASS MAPPING V2"),
  capT("**Bảng A.1.** 27 lớp PlantVillage ghép 1:1 với PlantDoc (n_pv: số ảnh PV gốc; n_pd: số ảnh PD)"),
  table(["Lớp PlantVillage", "Lớp PlantDoc", "Loại", "n_pv", "n_pd"], rows, [3.6, 2.8, 1.3, 0.8, 0.8], { numCols: true }),
  P(`Lớp PlantVillage bị loại (${excl.length}): ${excl.join("; ")}. Lớp PlantDoc \`Tomato_two_spotted_spider_mites_leaf\` (2 ảnh) bị loại vì không đủ ảnh để phân tầng.`, { noIndent: true, align: AlignmentType.LEFT }),
  H1("PHỤ LỤC B. NHẬT KÝ MỞ KHÓA PD-TEST"),
  capT("**Bảng B.1.** Nội dung `test_unlock_log.md` (notebook A1, một lần chạy, 28/11/2026 giờ Việt Nam)"),
  table(["Stage", "Mô hình", "Lý do", "Kết quả ghi nhận"], [
    ["B", "S0_baseline (3 seed)", "RQ1/RQ2 confirmatory", "acc 0.1450 · macro-F1 0.1335 (exact, TB 3 seed)"],
    ["B", "S1_basic_aug (3 seed)", "RQ1/RQ2 confirmatory", "acc 0.2087 · macro-F1 0.1896 (exact, TB 3 seed)"],
    ["B", "S3_field_aug (3 seed)", "RQ1/RQ2 confirmatory", "acc 0.2230 · macro-F1 0.2091 (exact, TB 3 seed)"],
    ["E+", "BNadapt-S0_baseline_s0", "RQ2 BN-adapt (zero label)", "acc 0.1732 · macro-F1 0.1795 (exact)"],
    ["E/E+", "linear probe cnn, cnn_bn, dinov2", "RQ3 learning curve", "budget_curve_*_pd_test.csv"],
    ["D", "18 checkpoint full FT", "RQ3 full FT", "budget_curve_fullft_pd_test.csv"],
  ], [0.8, 2.6, 2.2, 3.4], { numCols: false }),
  note("Tổng 6 lần mở khóa. Ngày trong log gốc là 27/11/2026 theo giờ UTC của Kaggle. Người chạy: Người A."),
  H1("PHỤ LỤC C. NOTEBOOK VÀ ARTIFACT ĐỂ TÁI LẬP"),
  capT("**Bảng C.1.** Notebook (Kaggle, private) và artifact chính"),
  table(["Tên", "Nội dung", "Ghi chú"], [
    ["05_make_pv_split", "split PlantVillage v3", "pv_split.csv SHA `26375d94…`"],
    ["06c_reconstruct_pd_test_manifest", "dựng lại manifest PD-test", "SHA khớp `897f21bb…`; chỉ Người A"],
    ["b1-stage-a-screening v2", "Stage A, 4 run", "~3.4 GPU-h; survivors S1, S3"],
    ["b2-stage-b-confirmation v1", "Stage B, 6 run + 3 checkpoint seed 0", "13,735 s"],
    ["b3-stage-d-e-e-plus-v2", "feature, BN-adapt, probe PD-val, Stage D, latency", "8,268 s"],
    ["a1-pd-test-unlock v1", "toàn bộ đánh giá PD-test", "5,135 s; không chạy lại"],
    ["b4-figures-tables-v2", "hình và bảng (CPU)", "từ output A1, B2, B3"],
    ["c1-pdval-sanity", "kiểm tra pipeline trên PD-val (CPU)", "không chạm PD-test"],
    ["b-person-training v2 (dataset)", "code huấn luyện và đánh giá", "src/class_list.py mapping v2"],
  ], [3, 3.2, 2.8], { numCols: false }),
  P("Các tệp ghi nguồn gốc dữ liệu và quy trình trong repo: `DATA_PROVENANCE.md` (nguồn, phiên bản, SHA-256), `analysis_plan.md` (kế hoạch phân tích), `test_unlock_log.md` (nhật ký mở khóa), `notebooks/mapping_agreement.md` (đồng thuận mapping), `B_person/CHANGES_v4.3.md` (thay đổi code).", { noIndent: true }),
  H1("PHÂN CÔNG NHIỆM VỤ"),
  table(["Thành viên", "Vai trò", "Công việc chính"], [
    ["Người A", "Data & Protocol", "probe dữ liệu, loại trùng, split PV/PD, đóng băng PD-test, mapping (độc lập), chạy B1–B3 trên Kaggle, đánh giá PD-test (A1), hình và bảng, viết báo cáo"],
    ["Người B", "Training & Benchmark", "mapping (độc lập), code huấn luyện và đánh giá, thiết kế augmentation, viết báo cáo"],
  ], [1.5, 2, 5.5], { numCols: false }),
  note("[Nhóm kiểm tra và chỉnh lại bảng phân công cho đúng thực tế.]"),
];

module.exports = { ch5, refs, appendix };
