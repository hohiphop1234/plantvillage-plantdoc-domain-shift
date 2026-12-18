const { D, P, PN, B, N, H1, H1n, H2, H3, table, capT, capF, note, blank, pb } = require("./lib");
const { Paragraph, TextRun, AlignmentType, TableOfContents } = D;
const T = (text, size, o = {}) => new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: o.after ?? 120, before: o.before ?? 0 },
  children: [new TextRun({ text, font: "Times New Roman", size, bold: o.bold, italics: o.italics })] });

const cover = [
  T("[TÊN TRƯỜNG]", 28, { bold: true }),
  T("[TÊN KHOA]", 28, { bold: true, after: 1400 }),
  T("TIỂU LUẬN CHUYÊN NGÀNH", 36, { bold: true, after: 600 }),
  T("EVALUATING AND IMPROVING CNN-BASED PLANT DISEASE CLASSIFICATION UNDER DOMAIN SHIFT: FROM LABORATORY TO REAL-FIELD CONDITIONS", 30, { bold: true, after: 300 }),
  T("ĐÁNH GIÁ VÀ CẢI THIỆN PHÂN LOẠI BỆNH CÂY TRỒNG BẰNG CNN DƯỚI DỊCH CHUYỂN MIỀN: TỪ ẢNH PHÒNG THÍ NGHIỆM ĐẾN ĐIỀU KIỆN NGOÀI ĐỒNG", 26, { italics: true, after: 1400 }),
  PN("GVHD:            [Họ tên giảng viên hướng dẫn]", { align: AlignmentType.LEFT, run: { size: 26 }, before: 0 }),
  PN("Sinh viên:        [Họ tên Người A] — [MSSV]", { align: AlignmentType.LEFT, run: { size: 26 } }),
  PN("                       [Họ tên Người B] — [MSSV]", { align: AlignmentType.LEFT, run: { size: 26 }, after: 1600 }),
  T("TP. Hồ Chí Minh, tháng 12 năm 2026", 26, { italics: true }),
];

const thanks = [
  H1n("LỜI CẢM ƠN"),
  P("[Nhóm điền lời cảm ơn gửi giảng viên hướng dẫn, khoa và những người đã hỗ trợ trong quá trình thực hiện tiểu luận.]"),
];

const abstractVN = [
  H1("TÓM TẮT"),
  P("Các mô hình CNN đạt độ chính xác gần tuyệt đối trên PlantVillage, bộ ảnh lá cây chụp trên nền đồng nhất. Tuy vậy, hiệu năng của chúng trên ảnh ngoài đồng chưa được đo dưới một protocol chặt chẽ. Tiểu luận này định lượng mức suy giảm khi chuyển ResNet-18 (tiền huấn luyện ImageNet) từ PlantVillage sang PlantDoc. Nhóm cũng đánh giá ba nhóm chiến lược thích nghi chi phí thấp: augmentation không dùng nhãn đích, thích nghi thống kê BatchNorm, và dùng một lượng nhỏ nhãn đích."),
  P("Toàn bộ thực nghiệm dùng một protocol cố định. Label space gồm 27 lớp ghép 1:1, do hai người lập độc lập (Cohen's kappa 0.971). PlantVillage được chia train/val/test theo nhóm lá với 21 ảnh trùng byte đã bị loại. Tập kiểm tra PlantDoc gồm 1,168 ảnh, được đóng băng bằng SHA-256 và chỉ đánh giá trong một lần chạy duy nhất, có ghi nhật ký. Mọi so sánh dùng 3 seed, khoảng tin cậy bootstrap ghép cặp, kiểm định McNemar, và một luật kết luận đã cam kết trước."),
  P("Kết quả cho thấy khoảng cách miền rất lớn. Macro-F1 của baseline giảm từ 0.996 trên PlantVillage xuống 0.133 trên PlantDoc. Augmentation hướng thực địa và augmentation cơ bản cải thiện một cách nhất quán, lần lượt +0.076 và +0.056 macro-F1, nhưng chỉ thu hồi chưa đến 10% mức suy giảm. Thứ hạng checkpoint trên PlantVillage-val không tương quan với thứ hạng trên PlantDoc (Kendall τ = −0.028). Khi có nhãn đích, đặc trưng DINOv2 đóng băng kèm linear probe đạt 0.351 macro-F1 chỉ với 27 ảnh có nhãn và 0.719 với 1,489 ảnh. Mức này cao hơn full fine-tune ResNet-18 ở mọi ngân sách nhãn. Đo latency trên CPU cho thấy MobileNetV3-Small nhanh gấp 3 lần ResNet-18."),
  P("**Từ khóa:** phân loại bệnh cây, dịch chuyển miền, PlantVillage, PlantDoc, transfer learning, data augmentation, BatchNorm adaptation, foundation model, DINOv2."),
];

const abstractEN = [
  H1("ABSTRACT"),
  P("CNN classifiers reach near-perfect accuracy on PlantVillage, a laboratory-like leaf dataset, yet their behaviour on field images has rarely been measured under a strict protocol. This study quantifies the degradation of an ImageNet-pretrained ResNet-18 transferred from PlantVillage to PlantDoc, and evaluates three groups of low-cost adaptation: target-label-free augmentation, BatchNorm-statistics adaptation, and limited-label target supervision."),
  P("All experiments share one fixed protocol: a 27-class one-to-one label mapping built independently by two annotators (Cohen's kappa 0.971), group-aware PlantVillage splits with byte-identical duplicates removed, and a 1,168-image PlantDoc test set frozen by SHA-256 and evaluated in a single logged run. Comparisons use three seeds, paired bootstrap confidence intervals, McNemar's test and a pre-committed decision rule."),
  P("The domain gap is large: baseline macro-F1 drops from 0.996 on PlantVillage to 0.133 on PlantDoc. Field-oriented and basic augmentation yield consistent but small gains (+0.076 and +0.056 macro-F1), recovering less than 10% of the gap. Checkpoint rankings on PlantVillage validation do not predict PlantDoc rankings (Kendall τ = −0.028). With target labels, a frozen DINOv2 feature extractor with a linear probe reaches 0.351 macro-F1 from only 27 labelled images and 0.719 from 1,489, outperforming full fine-tuning of ResNet-18 at every label budget. On CPU, MobileNetV3-Small runs three times faster than ResNet-18."),
  P("**Keywords:** plant disease classification, domain shift, PlantVillage, PlantDoc, transfer learning, data augmentation, BatchNorm adaptation, foundation model, DINOv2."),
];

const toc = [
  H1("MỤC LỤC"),
  new TableOfContents("Mục lục", { hyperlink: true, headingStyleRange: "1-3" }),
];

const lists = [
  H1("DANH MỤC BẢNG"),
  ...["Bảng 3.1. Dữ liệu PlantVillage qua các bước xử lý", "Bảng 3.2. Split PlantVillage v3", "Bảng 3.3. Split PlantDoc",
    "Bảng 3.4. Kết quả lập class mapping v2", "Bảng 3.5. Bốn chiến lược augmentation", "Bảng 3.6. Cấu hình huấn luyện",
    "Bảng 3.7. Các đường thích nghi dùng nhãn đích", "Bảng 3.8. Luật kỷ luật PD-test",
    "Bảng 4.1. Kết quả sàng lọc Stage A", "Bảng 4.2. Domain gap PV-val so với PD-test", "Bảng 4.3. Chênh lệch so với baseline (RQ2)",
    "Bảng 4.4. PV-val và PD-test của từng checkpoint", "Bảng 4.5. Macro-F1 theo số nhãn PlantDoc (RQ3)",
    "Bảng 4.6. Số nhãn tối thiểu để vượt zero-shot", "Bảng 4.7. Latency CPU (RQ4)", "Bảng 4.8. Zero-shot trên PD-val (phân tích lỗi)",
    "Bảng 5.1. Tóm tắt câu trả lời cho các câu hỏi nghiên cứu", "Bảng A.1. Class mapping v2", "Bảng B.1. Nhật ký mở khóa PD-test", "Bảng C.1. Notebook và artifact"].map(t => PN(t)),
  H1("DANH MỤC HÌNH"),
  ...["Hình 3.1. Pipeline thực nghiệm và luồng dữ liệu", "Hình 4.1. Domain gap PlantVillage → PlantDoc",
    "Hình 4.2. Chênh lệch macro-F1 so với baseline (RQ2)", "Hình 4.3. PV-val so với PD-test cho 9 checkpoint",
    "Hình 4.4. Label-budget curve trên PD-test (RQ3)"].map(t => PN(t)),
];

const abbr = [
  H1("DANH MỤC TỪ VIẾT TẮT"),
  table(["Viết tắt", "Ý nghĩa"], [
    ["PV", "PlantVillage — miền nguồn (ảnh kiểu phòng thí nghiệm)"],
    ["PD", "PlantDoc — miền đích (ảnh ngoài đồng, proxy cho điều kiện thực địa)"],
    ["CNN", "Convolutional Neural Network — mạng nơ-ron tích chập"],
    ["BN", "Batch Normalization"],
    ["BN-adapt", "Thích nghi thống kê BatchNorm trên ảnh đích không nhãn"],
    ["FT", "Fine-tuning — tinh chỉnh"],
    ["LP", "Linear probe — huấn luyện bộ phân loại tuyến tính trên đặc trưng đóng băng"],
    ["DINOv2", "Mô hình nền tự giám sát ViT của Meta (dùng bản ViT-S/14, đóng băng)"],
    ["ViT", "Vision Transformer"],
    ["CI", "Confidence interval — khoảng tin cậy"],
    ["RQ", "Research question — câu hỏi nghiên cứu"],
    ["GPU-h", "Giờ GPU"],
    ["MAD", "Median absolute deviation"],
    ["SHA-256", "Hàm băm dùng để đóng băng và kiểm chứng tệp dữ liệu"],
  ], [1.3, 5]),
];

// ---------------- CHƯƠNG 1
const ch1 = [
  H1n("CHƯƠNG 1. GIỚI THIỆU"),
  H2("1.1. Bối cảnh"),
  P("Bệnh cây trồng gây thất thoát lớn cho sản xuất nông nghiệp, và chẩn đoán sớm phụ thuộc vào chuyên gia vốn không phải lúc nào cũng có mặt. Học sâu, đặc biệt là CNN, đã được đề xuất như một công cụ chẩn đoán qua ảnh chụp lá bằng điện thoại. Kết quả trên PlantVillage [1], bộ dữ liệu công khai lớn nhất về bệnh lá cây, rất ấn tượng: Mohanty và cộng sự đạt 99.35% accuracy [2], Ferentinos đạt trên 99% [4]."),
  P("Những con số này có một điều kiện đi kèm. Ảnh PlantVillage là một lá tách rời, chụp trên nền đồng nhất, ánh sáng kiểm soát. Ảnh ngoài đồng thì có nền rối, nhiều lá chồng lên nhau, ánh sáng và góc chụp thay đổi. Mohanty và cộng sự đã ghi nhận accuracy giảm còn khoảng 31% khi thử mô hình trên ảnh lấy từ nguồn khác [2]. Barbedo cũng chỉ ra rằng sự khác biệt về điều kiện thu ảnh là rào cản chính khi đưa các mô hình này ra thực tế [5]. Sự khác biệt về phân phối giữa dữ liệu huấn luyện và dữ liệu triển khai như vậy gọi là **dịch chuyển miền** (domain shift)."),
  H2("1.2. Vấn đề nghiên cứu"),
  P("Dù khoảng cách giữa PlantVillage và ảnh thực địa đã được biết đến, các con số báo cáo khó so sánh với nhau. Nguyên nhân là mỗi nghiên cứu dùng một cách ghép lớp, một cách chia dữ liệu và một tập kiểm tra khác nhau. Nhiều nghiên cứu chọn mô hình hoặc siêu tham số trên chính tập kiểm tra của miền đích, khiến kết quả lạc quan quá mức. Ngoài ra, rất ít nghiên cứu so sánh các chiến lược thích nghi *chi phí thấp* với nhau dưới cùng một protocol. Đây là những chiến lược mà một nhóm nhỏ, không có cụm GPU, có thể thực sự áp dụng."),
  P("Tiểu luận đặt câu hỏi: dưới một protocol PlantVillage → PlantDoc cố định và chặt chẽ, khoảng cách miền lớn đến mức nào, và các chiến lược thích nghi chi phí thấp thu hẹp được bao nhiêu?"),
  H2("1.3. Mục tiêu và câu hỏi nghiên cứu"),
  P("Tiểu luận trả lời bốn câu hỏi nghiên cứu:", { noIndent: true }),
  B("**RQ1 — Khoảng cách miền:** CNN huấn luyện trên PlantVillage giảm hiệu năng bao nhiêu khi đánh giá trên PlantDoc, với cùng một label space đã ghép?"),
  B("**RQ2 — Thích nghi không dùng nhãn đích:** augmentation (cơ bản, CutMix, hướng thực địa) và thích nghi thống kê BatchNorm cải thiện được bao nhiêu, và cải thiện đó có nhất quán qua các seed hay không?"),
  B("**RQ3 — Ngân sách nhãn đích:** cần bao nhiêu ảnh PlantDoc có nhãn để đạt một mức cải thiện nhất định, khi dùng linear probe, full fine-tuning, hoặc đặc trưng của foundation model đóng băng?"),
  B("**RQ4 — Chi phí triển khai (rút gọn):** ba kiến trúc ResNet-18, EfficientNet-B0 và MobileNetV3-Small khác nhau thế nào về latency CPU, số tham số và kích thước mô hình?"),
  P("Ngoài bốn câu hỏi trên, tiểu luận kiểm tra một câu hỏi phương pháp luận: độ chính xác trên tập validation của miền nguồn có dự đoán được thứ hạng của các mô hình trên miền đích hay không."),
  H2("1.4. Phạm vi và định nghĩa"),
  B("**Miền nguồn** là PlantVillage (biến thể color): ảnh lá đơn, nền kiểm soát. Tiểu luận gọi đây là ảnh *kiểu phòng thí nghiệm* (laboratory-like), không khẳng định đây là ảnh được kiểm chứng trong phòng thí nghiệm."),
  B("**Miền đích** là PlantDoc (bản phân loại) [3]: ảnh thu thập từ web trong điều kiện thực địa. Đây là một **proxy** cho điều kiện ngoài đồng, không đại diện cho mọi điều kiện canh tác."),
  B("**Chi phí thấp** nghĩa là không thu thập dữ liệu quy mô lớn, không huấn luyện từ đầu, và không cần cụm GPU. Toàn bộ thực nghiệm chạy trên Kaggle Notebook với GPU T4."),
  B("Kiến trúc chính là ResNet-18 [6]. Phần huấn luyện EfficientNet-B0 và MobileNetV3-Small (Stage C) bị cắt do giới hạn thời gian; RQ4 chỉ đo chi phí suy luận của ba kiến trúc."),
  H2("1.5. Đóng góp"),
  N("Một protocol đánh giá PlantVillage → PlantDoc có thể tái lập: class mapping 27 lớp công khai kèm chỉ số đồng thuận, phân tích trùng lặp ảnh có kiểm chứng, PD-test đóng băng bằng SHA-256, và nhật ký mọi lần mở khóa tập kiểm tra.", "num1"),
  N("Đo lường có kiểm soát (3 seed, bootstrap ghép cặp, McNemar, luật kết luận cam kết trước) cho thấy augmentation cải thiện nhất quán nhưng nhỏ, chỉ thu hồi chưa đến 10% khoảng cách miền.", "num1"),
  N("Bằng chứng thực nghiệm rằng PV-val không xếp hạng được mô hình cho miền đích (Kendall τ = −0.028). Kết quả này có hệ quả trực tiếp đến cách chọn mô hình khi triển khai.", "num1"),
  N("Learning curve dày theo ngân sách nhãn (8 mức, 30 lần lấy mẫu mỗi mức) cho ba loại đặc trưng và full fine-tuning. Kết quả cho thấy foundation model đóng băng hiệu quả hơn hẳn mọi cách dựa trên CNN huấn luyện từ PlantVillage.", "num1"),
  H2("1.6. Bố cục tiểu luận"),
  P("Chương 2 trình bày cơ sở lý thuyết và các công trình liên quan. Chương 3 mô tả dữ liệu, class mapping, mô hình, các chiến lược thích nghi và protocol đánh giá. Chương 4 báo cáo kết quả cho từng câu hỏi nghiên cứu, kèm phân tích lỗi. Chương 5 thảo luận ý nghĩa, hạn chế và hướng phát triển. Phụ lục liệt kê class mapping đầy đủ, nhật ký mở khóa PD-test và danh sách artifact để tái lập."),
];

// ---------------- CHƯƠNG 2
const ch2 = [
  H1("CHƯƠNG 2. CƠ SỞ LÝ THUYẾT VÀ CÔNG TRÌNH LIÊN QUAN"),
  H2("2.1. CNN và transfer learning"),
  P("CNN học biểu diễn ảnh theo tầng: các tầng đầu bắt cạnh và kết cấu, các tầng sau tổ hợp thành khái niệm cấp cao. ResNet [6] thêm kết nối tắt (residual connection), cho phép huấn luyện mạng sâu ổn định. ResNet-18 có khoảng 11.2 triệu tham số và là backbone phổ biến cho các bài toán quy mô vừa. EfficientNet [7] cân bằng độ sâu, độ rộng và độ phân giải theo một hệ số chung. MobileNetV3 [8] được thiết kế bằng tìm kiếm kiến trúc cho thiết bị di động."),
  P("Transfer learning khởi tạo mạng từ trọng số tiền huấn luyện trên ImageNet [9] rồi tinh chỉnh trên dữ liệu của bài toán. Kornblith và cộng sự cho thấy mô hình tốt hơn trên ImageNet nhìn chung chuyển giao tốt hơn [10]. Có hai cách dùng mô hình tiền huấn luyện: **linear probe** giữ nguyên backbone và chỉ học một bộ phân loại tuyến tính trên đặc trưng; **full fine-tuning** cập nhật toàn bộ trọng số. Kumar và cộng sự chỉ ra rằng full fine-tuning có thể làm méo đặc trưng tiền huấn luyện và kém hơn linear probe khi kiểm tra ngoài phân phối [28]."),
  H2("2.2. Dịch chuyển miền"),
  P("Gọi miền nguồn là phân phối P_S(x, y) dùng để huấn luyện và miền đích là P_T(x, y) lúc triển khai. Dịch chuyển miền xảy ra khi P_S ≠ P_T. Trường hợp thường gặp là **covariate shift**: phân phối ảnh P(x) đổi (nền, ánh sáng, độ phân giải) trong khi quan hệ P(y|x) giữ nguyên. Ben-David và cộng sự chứng minh rằng sai số trên miền đích bị chặn trên bởi tổng của ba thành phần [11]:"),
  B("sai số trên miền nguồn;"),
  B("một độ đo khoảng cách giữa hai miền;"),
  B("sai số của bộ phân loại lý tưởng chung cho cả hai miền."),
  P("Hệ quả là một mô hình gần hoàn hảo trên miền nguồn vẫn có thể thất bại trên miền đích nếu hai miền cách xa nhau."),
  P("Các phương pháp domain adaptation kinh điển như DANN [12] học đặc trưng bất biến miền bằng huấn luyện đối kháng. Các phương pháp này cần dữ liệu đích (có thể không nhãn) trong lúc huấn luyện và tốn chi phí tinh chỉnh đáng kể. Bộ benchmark WILDS [17] tổng hợp nhiều dịch chuyển miền thực tế và cho thấy khoảng cách giữa hiệu năng trong và ngoài phân phối vẫn còn lớn với hầu hết các phương pháp."),
  H2("2.3. Các chiến lược thích nghi chi phí thấp"),
  H3("2.3.1. Data augmentation"),
  P("Augmentation biến đổi ảnh huấn luyện để mô hình bền hơn với các biến thể có thể gặp lúc kiểm tra. Augmentation cơ bản gồm lật, xoay, cắt ngẫu nhiên và thay đổi màu nhẹ. mixup [14] trộn tuyến tính hai ảnh và nhãn của chúng. CutMix [15] dán một vùng của ảnh này sang ảnh khác và trộn nhãn theo tỉ lệ diện tích. Random erasing [27] xóa ngẫu nhiên một vùng chữ nhật để mô phỏng che khuất. Trong bài toán bệnh cây, augmentation *hướng thực địa* (làm mờ, biến dạng phối cảnh, thay đổi màu mạnh, che khuất) nhằm thu hẹp khoảng cách về điều kiện chụp. Augmentation không cần nhãn miền đích, nên chi phí chú thích bằng 0."),
  H3("2.3.2. Thích nghi thống kê BatchNorm"),
  P("BatchNorm chuẩn hóa đặc trưng bằng trung bình và phương sai ước lượng trên dữ liệu huấn luyện. Khi miền đổi, các thống kê này lệch. AdaBN [13] đề xuất tính lại thống kê BatchNorm trên dữ liệu miền đích không nhãn, giữ nguyên mọi trọng số khác. Phương pháp này không cần nhãn và không cần lan truyền ngược, chỉ cần một lượt suy luận qua ảnh đích."),
  H3("2.3.3. Dùng ít nhãn miền đích"),
  P("Khi có thể gán nhãn một ít ảnh miền đích, hai cách rẻ nhất là linear probe trên đặc trưng đã trích sẵn và full fine-tuning với ngân sách nhãn nhỏ. Câu hỏi thực tế là cần bao nhiêu nhãn. Câu trả lời được biểu diễn bằng **learning curve**: hiệu năng trên miền đích theo số ảnh có nhãn."),
  H3("2.3.4. Foundation model tự giám sát"),
  P("DINOv2 [16] là họ Vision Transformer huấn luyện tự giám sát trên tập ảnh lớn đã được tuyển chọn. Đặc trưng của DINOv2 dùng tốt cho nhiều bài toán mà không cần tinh chỉnh. Vì backbone đóng băng, chi phí chỉ là một lượt suy luận qua ảnh đích và huấn luyện một bộ phân loại tuyến tính. Đây là một baseline chi phí thấp mà mọi đánh giá thích nghi miền hiện nay nên so sánh cùng."),
  H2("2.4. Dữ liệu bệnh cây và khoảng cách phòng thí nghiệm – thực địa"),
  P("PlantVillage [1] gồm khoảng 54,000 ảnh lá của 14 loài cây và 26 bệnh, chụp trên nền đồng nhất; Mohanty và cộng sự tổ chức bộ ảnh này thành 38 lớp (bệnh và lá khỏe) [2]. Các mô hình CNN đạt trên 99% accuracy trên bộ này [2], [4]. PlantDoc [3] được xây dựng để phản ánh điều kiện thực tế: 2,598 ảnh thu thập từ Internet, thuộc 13 loài cây và tối đa 17 loại bệnh. Bản phân loại công khai trên Kaggle mà nhóm sử dụng có 2,922 ảnh và 28 lớp. Ảnh PlantDoc có nền phức tạp, nhiều lá, kích thước và chất lượng không đồng nhất."),
  P("Các nghiên cứu chuyển giao từ PlantVillage sang ảnh thực địa đều ghi nhận mức suy giảm lớn [2], [5]. Một báo cáo gần đây dùng MobileNetV2 huấn luyện trên PlantVillage và kiểm tra zero-shot trên PlantDoc đạt 34.55% accuracy và weighted F1 29.88% [24]. Các con số này khó so sánh trực tiếp với nhau vì khác label space, khác split, khác metric và khác cách chọn mô hình."),
  H2("2.5. Đánh giá và chọn mô hình dưới dịch chuyển miền"),
  P("Gulrajani và Lopez-Paz chỉ ra rằng kết luận về các phương pháp domain generalization phụ thuộc mạnh vào cách chọn mô hình [18]. Chọn trên validation của miền nguồn là cách duy nhất không rò rỉ thông tin đích, nhưng có thể chọn sai. Chọn trên tập kiểm tra đích thì cho kết quả lạc quan không thực tế. Vì vậy, tiểu luận tách rõ vai trò của từng tập dữ liệu (Mục 3.9) và đo trực tiếp mức tương quan giữa thứ hạng trên PV-val và PD-test."),
  P("Về thống kê, so sánh hai bộ phân loại trên cùng một tập kiểm tra nên dùng kiểm định ghép cặp. Kiểm định McNemar [20] xét các mẫu mà hai bộ phân loại cho kết quả khác nhau, và được khuyến nghị cho trường hợp chỉ có một tập kiểm tra [21]. Bootstrap [19] cho khoảng tin cậy của chênh lệch metric mà không cần giả định phân phối. Kendall τ [22] đo mức đồng thuận giữa hai thứ hạng. Cohen's kappa [23] đo mức đồng thuận giữa hai người gán nhãn sau khi loại trừ phần trùng hợp ngẫu nhiên."),
  H2("2.6. Khoảng trống nghiên cứu"),
  P("Trong phạm vi các tài liệu nhóm khảo sát, nhóm chưa tìm thấy nghiên cứu nào đánh giá đồng thời các chiến lược sau cho cặp PlantVillage → PlantDoc dưới một protocol duy nhất:"),
  B("chỉ huấn luyện trên miền nguồn;"),
  B("thích nghi bằng augmentation;"),
  B("thích nghi thống kê BatchNorm;"),
  B("tinh chỉnh với ít nhãn;"),
  B("foundation model đóng băng, đánh giá trên cùng các ngân sách nhãn."),
  P("Protocol đó còn phải công bố class mapping, có phân tích trùng lặp ảnh, dùng nhiều seed và phân tích chi phí triển khai. Tiểu luận hướng tới lấp khoảng trống này ở quy mô một tiểu luận chuyên ngành."),
];

module.exports = { cover, thanks, abstractVN, abstractEN, toc, lists, abbr, ch1, ch2 };
