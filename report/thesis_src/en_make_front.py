"""Tạo en_front.js (phần đầu tiếng Anh) từ ute_front.js."""
import pathlib
HERE = pathlib.Path(__file__).parent
s = (HERE / "ute_front.js").read_text(encoding="utf-8")
R = [
 ('truong: "TRƯỜNG ĐẠI HỌC CÔNG NGHỆ KỸ THUẬT THÀNH PHỐ HỒ CHÍ MINH"', 'truong: "HO CHI MINH CITY UNIVERSITY OF TECHNOLOGY AND ENGINEERING"'),
 ('truongNgan: ["Trường Đại học Công nghệ Kỹ thuật", "Thành phố Hồ Chí Minh"]', 'truongNgan: ["Ho Chi Minh City University of", "Technology and Engineering"]'),
 ('khoa: "KHOA ĐÀO TẠO TIÊN TIẾN"', 'khoa: "FACULTY OF ADVANCED TRAINING"'),
 ('khoaNgan: "Khoa Đào tạo Tiên tiến"', 'khoaNgan: "Faculty of Advanced Training"'),
 ('tenVN: ["ĐÁNH GIÁ VÀ CẢI THIỆN PHÂN LOẠI BỆNH CÂY TRỒNG", "BẰNG CNN DƯỚI DỊCH CHUYỂN MIỀN:", "TỪ ẢNH PHÒNG THÍ NGHIỆM ĐẾN ĐIỀU KIỆN NGOÀI ĐỒNG"]',
  'tenVN: ["EVALUATING AND IMPROVING CNN-BASED", "PLANT DISEASE CLASSIFICATION UNDER DOMAIN SHIFT:", "FROM LABORATORY TO REAL-FIELD CONDITIONS"]'),
 ('tenVNdong: "Đánh giá và cải thiện phân loại bệnh cây trồng bằng CNN dưới dịch chuyển miền: từ ảnh phòng thí nghiệm đến điều kiện ngoài đồng"',
  'tenVNdong: "Evaluating and Improving CNN-Based Plant Disease Classification Under Domain Shift: From Laboratory to Real-Field Conditions"'),
 ('gvhd: "[Học hàm, học vị, họ tên GVHD]"', 'gvhd: "[Title and full name of supervisor]"'),
 ('maMon: "[Mã môn]"', 'maMon: "[Course code]"'),
 ('sv: [["[Họ tên sinh viên 1]", "[MSSV 1]"], ["[Họ tên sinh viên 2]", "[MSSV 2]"]]', 'sv: [["[Student 1 full name]", "[Student ID 1]"], ["[Student 2 full name]", "[Student ID 2]"]]'),
 ('thoiGian: "[dd/mm/2026] – [dd/mm/2026]"', 'thoiGian: "[dd/mm/2026] – [dd/mm/2026]"'),
 ('thangNam: "TP. Hồ Chí Minh, tháng 12, 2026"', 'thangNam: "Ho Chi Minh City, December 2026"'),
 ('C("BỘ GIÁO DỤC VÀ ĐÀO TẠO"', 'C("MINISTRY OF EDUCATION AND TRAINING"'),
 ('C("BÁO CÁO TIỂU LUẬN CHUYÊN NGÀNH", 32', 'C("SPECIALIZED ESSAY REPORT", 32'),
 ('{ text: "GVHD", bold: true }', '{ text: "Supervisor", bold: true }'),
 ('{ text: "Mã môn", bold: true }', '{ text: "Course code", bold: true }'),
 ('C("SVTH", 26', 'C("Students", 26'),
 ('cell([["CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM", true], ["Độc lập – Tự do – Hạnh phúc", true]], 1)',
  'cell([["SOCIALIST REPUBLIC OF VIETNAM", true], ["Independence – Freedom – Happiness", true]], 1)'),
 ('{ text: "Họ và tên sinh viên 1: ", bold: true }', '{ text: "Student 1: ", bold: true }'),
 ('{ text: "Họ và tên sinh viên 2: ", bold: true }', '{ text: "Student 2: ", bold: true }'),
 ('{ text: "MSSV: ", bold: true }', '{ text: "Student ID: ", bold: true }'),
 ('{ text: "Học phần: ", bold: true }, "Tiểu luận chuyên ngành"', '{ text: "Course: ", bold: true }, "Specialized Essay"'),
 ('{ text: "Tên đề tài: ", bold: true }', '{ text: "Topic: ", bold: true }'),
 ('{ text: "Thời gian thực hiện: ", bold: true }', '{ text: "Period: ", bold: true }'),
 ('{ text: "Nhận xét:", bold: true }', '{ text: "Comments:", bold: true }'),
 ('"1. Về nội dung đề tài và khối lượng công việc thực hiện:"', '"1. Content of the topic and workload:"'),
 ('"2. Ưu điểm:"', '"2. Strengths:"'), ('"3. Nhược điểm:"', '"3. Weaknesses:"'),
 ('"4. Đề nghị cho bảo vệ hay không? (chấp thuận hoặc từ chối): ............................................"', '"4. Recommended for defence? (approve or reject): ............................................"'),
 ('"5. Đánh giá loại: ...................................................................."', '"5. Grade: ...................................................................."'),
 ('"6. Điểm: (số) ........................ (chữ) .............................................................."', '"6. Score: (number) ........................ (in words) ......................................................"'),
 ('{ text: "TP. Hồ Chí Minh, ngày ...... tháng ...... năm 2026", italics: true }', '{ text: "Ho Chi Minh City, ...... / ...... / 2026", italics: true }'),
 ('{ text: "(ký và ghi rõ họ tên)", italics: true }', '{ text: "(signature and full name)", italics: true }'),
 ('gvLabel.includes("hướng dẫn") ? INFO.gvhd : "[Họ tên giảng viên phản biện]"', 'gvLabel.includes("Supervisor") ? INFO.gvhd : "[Full name of reviewer]"'),
 ('phieu("PHIẾU NHẬN XÉT CỦA GIẢNG VIÊN HƯỚNG DẪN", "Giảng viên hướng dẫn", "GIẢNG VIÊN HƯỚNG DẪN")', 'phieu("SUPERVISOR\'S EVALUATION FORM", "Supervisor", "SUPERVISOR")'),
 ('phieu("PHIẾU NHẬN XÉT CỦA GIẢNG VIÊN PHẢN BIỆN", "Giảng viên phản biện", "GIẢNG VIÊN PHẢN BIỆN")', 'phieu("REVIEWER\'S EVALUATION FORM", "Reviewer", "REVIEWER")'),
 ('H1n("LỜI CẢM ƠN")', 'H1n("ACKNOWLEDGEMENTS")'),
 ('P(`Nhóm xin chân thành cảm ơn ${INFO.gvhd}, giảng viên hướng dẫn học phần Tiểu luận chuyên ngành, đã tận tình định hướng và góp ý trong suốt quá trình thực hiện đề tài. [Nhóm bổ sung lời cảm ơn khác nếu cần.]`)',
  'P(`We sincerely thank ${INFO.gvhd}, supervisor of the Specialized Essay course, for the guidance and feedback throughout this project. [Add further acknowledgements if needed.]`)'),
 ('P("Do thời gian và nguồn lực tính toán còn hạn chế, báo cáo khó tránh khỏi thiếu sót. Nhóm kính mong nhận được nhận xét và góp ý của quý thầy cô để tiếp tục hoàn thiện đề tài.")',
  'P("Given the limited time and computing resources, this report may still contain shortcomings. We welcome comments from the faculty to improve the work further.")'),
 ('L(["Sinh viên thực hiện"]', 'L(["Students"]'),
 ('C("ĐỀ CƯƠNG TIỂU LUẬN CHUYÊN NGÀNH", 28', 'C("SPECIALIZED ESSAY PROPOSAL", 28'),
 ('{ text: "Chuyên ngành: ", bold: true }', '{ text: "Major: ", bold: true }'),
 ('{ text: "Lớp: ", bold: true }', '{ text: "Class: ", bold: true }'),
 ('{ text: "Thời gian làm tiểu luận: ", bold: true }', '{ text: "Period: ", bold: true }'),
 ('{ text: "Giảng viên hướng dẫn: ", bold: true }', '{ text: "Supervisor: ", bold: true }'),
 ('{ text: "NHIỆM VỤ CỦA TIỂU LUẬN", bold: true }', '{ text: "TASKS", bold: true }'),
 ('{ text: "1. Lý thuyết", bold: true }', '{ text: "1. Theory", bold: true }'),
 ('B("Khảo sát CNN, transfer learning và khái niệm dịch chuyển miền trong phân loại bệnh cây.")', 'B("Review CNNs, transfer learning and domain shift in plant disease classification.")'),
 ('B("Tìm hiểu các chiến lược thích nghi chi phí thấp: data augmentation, thích nghi thống kê BatchNorm, linear probe, fine-tuning với ít nhãn và foundation model (DINOv2).")',
  'B("Study low-cost adaptation strategies: data augmentation, BatchNorm-statistics adaptation, linear probing, few-label fine-tuning and foundation models (DINOv2).")'),
 ('B("Tìm hiểu các phương pháp đánh giá và kiểm định thống kê: macro-F1, bootstrap ghép cặp, McNemar, Kendall τ, Cohen\'s kappa.")',
  'B("Study evaluation and statistical testing: macro-F1, paired bootstrap, McNemar, Kendall τ, Cohen\'s kappa.")'),
 ('{ text: "2. Thực nghiệm", bold: true }', '{ text: "2. Experiments", bold: true }'),
 ('B("Phân tích và làm sạch PlantVillage và PlantDoc; lập class mapping 27 lớp độc lập bởi hai người; chia dữ liệu chống rò rỉ; đóng băng tập kiểm tra PlantDoc bằng SHA-256.")',
  'B("Audit and clean PlantVillage and PlantDoc; build a 27-class mapping independently by two annotators; create leakage-aware splits; freeze the PlantDoc test set with SHA-256.")'),
 ('B("Huấn luyện ResNet-18 với 4 chiến lược augmentation theo protocol sàng lọc – xác nhận, 3 seed.")', 'B("Train ResNet-18 with 4 augmentation strategies under a screening–confirmation protocol with 3 seeds.")'),
 ('B("Thực hiện BN-adapt, linear probe trên đặc trưng CNN và DINOv2 theo 8 mức ngân sách nhãn, và full fine-tuning với 6 mức ngân sách.")',
  'B("Run BN-adapt, linear probes on CNN and DINOv2 features over 8 label budgets, and full fine-tuning over 6 budgets.")'),
 ('{ text: "3. Đánh giá và phân tích kết quả", bold: true }', '{ text: "3. Evaluation and analysis", bold: true }'),
 ('B("Đánh giá một lần trên tập kiểm tra PlantDoc, có ghi nhật ký; kiểm định thống kê theo luật đã cam kết trước.")', 'B("Evaluate once on the PlantDoc test set with a logged unlock; test statistically under a pre-committed rule.")'),
 ('B("Phân tích lỗi, đo latency CPU của ba kiến trúc, tổng hợp hình và bảng, xác định giới hạn của nghiên cứu.")', 'B("Analyse errors, measure CPU latency of three architectures, compile figures and tables, and state limitations.")'),
 ('C("ĐỀ CƯƠNG VIẾT TIỂU LUẬN", 28', 'C("REPORT OUTLINE", 28'), ('C("MỤC LỤC", 26', 'C("CONTENTS", 26'),
 ('C("KẾ HOẠCH THỰC HIỆN", 28', 'C("WORK PLAN", 28'), ('C("(Thời gian dự kiến: 15 tuần)", 26', 'C("(Planned duration: 15 weeks)", 26'),
 ('table(["STT", "Thời gian", "Công việc", "Ghi chú"]', 'table(["No.", "Time", "Task", "Notes"]'),
 ('{ text: "NGƯỜI VIẾT ĐỀ CƯƠNG", bold: true }', '{ text: "PROPOSAL AUTHORS", bold: true }'),
 ('{ text: "Ý KIẾN CỦA GIẢNG VIÊN HƯỚNG DẪN", bold: true }', '{ text: "SUPERVISOR\'S COMMENTS", bold: true }'),
 ('{ text: "GIẢNG VIÊN HƯỚNG DẪN", bold: true }', '{ text: "SUPERVISOR", bold: true }'),
 ('H1("MỤC LỤC"), new TableOfContents("Mục lục"', 'H1("TABLE OF CONTENTS"), new TableOfContents("Contents"'),
 ('H1("DANH MỤC HÌNH")', 'H1("LIST OF FIGURES")'), ('H1("DANH MỤC BẢNG")', 'H1("LIST OF TABLES")'),
 ('{ type: TabStopType.LEFT, position: 1100 }, { type: TabStopType.LEFT, position: 1500 }', '{ type: TabStopType.LEFT, position: 1700 }, { type: TabStopType.LEFT, position: 2100 }'),
]
for a, b in R:
    assert a in s, a[:70]
    s = s.replace(a, b)
# work-plan rows, outline, lists
plan = {
 '"Khảo sát bài toán, xác định mục tiêu, câu hỏi nghiên cứu và phạm vi."': '"Define the problem, objectives, research questions and scope."',
 '"Khảo sát công trình liên quan; kiểm tra PlantVillage và PlantDoc (số ảnh, trùng lặp, nhóm lá)."': '"Review related work; audit PlantVillage and PlantDoc (counts, duplicates, leaf groups)."',
 '"Lập class mapping độc lập; chia dữ liệu chống rò rỉ; đóng băng PD-test bằng SHA-256; viết kế hoạch phân tích."': '"Build the class mapping independently; create leakage-aware splits; freeze PD-test with SHA-256; write the analysis plan."',
 '"Xây dựng code huấn luyện, trích đặc trưng, BN-adapt, linear probe, fine-tuning; kiểm thử trên dữ liệu giả."': '"Implement training, feature extraction, BN-adapt, linear probing and fine-tuning; test on synthetic data."',
 '"Stage A (sàng lọc 4 chiến lược) và Stage B (xác nhận 3 seed) trên Kaggle."': '"Stage A (screening 4 strategies) and Stage B (confirmation, 3 seeds) on Kaggle."',
 '"Trích đặc trưng CNN/DINOv2, BN-adapt, learning curve trên PD-val, full fine-tuning 18 run."': '"Extract CNN/DINOv2 features, BN-adapt, PD-val learning curves, 18 full fine-tuning runs."',
 '"Đánh giá một lần trên PD-test (có nhật ký); kiểm định thống kê."': '"Single logged evaluation on PD-test; statistical testing."',
 '"Phân tích lỗi, đo latency, tổng hợp hình và bảng."': '"Error analysis, latency measurement, figures and tables."',
 '"Hoàn thiện báo cáo, đọc chéo, đối chiếu số liệu với artifact."': '"Finalize the report; cross-read; check every number against the artifacts."',
}
for a, b in plan.items():
    assert a in s, a[:50]; s = s.replace(a, b)
s = s.replace('"Tuần 1"', '"Week 1"').replace('"Tuần ', '"Weeks ')
start = s.index("const outline = [")
end = s.index("];", start) + 2
s = s[:start] + """const outline = [
  ["INTRODUCTION", 0], ["1. Rationale", 1], ["2. Objectives", 1], ["3. Approach and research methods", 1],
  ["3.1. Research subjects", 2], ["3.2. Scope", 2], ["4. Related work and research directions", 1], ["5. Results achieved", 1],
  ["MAIN CONTENT", 0], ["CHAPTER 1. THEORETICAL BACKGROUND", 0], ["1.1. CNNs and transfer learning", 1], ["1.2. Domain shift", 1], ["1.3. Low-cost adaptation strategies", 1], ["1.4. Evaluation and model selection under domain shift", 1], ["1.5. Chapter summary", 1],
  ["CHAPTER 2. DATA AND EVALUATION PROTOCOL", 0], ["2.1. Pipeline overview", 1], ["2.2. PlantVillage (source domain)", 1], ["2.3. PlantDoc (target domain)", 1], ["2.4. PlantVillage ↔ PlantDoc class mapping", 1], ["2.5. Preprocessing", 1], ["2.6. Metrics, statistics and decision rule", 1], ["2.7. PD-test discipline", 1], ["2.8. Chapter summary", 1],
  ["CHAPTER 3. MODELS AND ADAPTATION STRATEGIES", 0], ["3.1. Model and source-domain training", 1], ["3.2. Two-stage protocol: screening and confirmation", 1], ["3.3. Adaptation paths using target images", 1], ["3.4. Deployment cost measurement", 1], ["3.5. Environment and reproducibility", 1], ["3.6. Chapter summary", 1],
  ["CHAPTER 4. EXPERIMENTAL RESULTS AND DISCUSSION", 0], ["4.1. Strategy screening (Stage A)", 1], ["4.2. RQ1 — Domain gap", 1], ["4.3. RQ2 — Augmentation and BN-adapt", 1], ["4.4. PV-val does not rank models for PD-test", 1], ["4.5. RQ3 — How many PlantDoc labels are needed?", 1], ["4.6. RQ4 (reduced) — CPU inference cost", 1], ["4.7. Error analysis on PD-val", 1], ["4.8. Discussion", 1], ["4.9. Chapter summary", 1],
  ["CONCLUSION", 0], ["REFERENCES", 0], ["APPENDICES", 0],
];""" + s[end:]
for a, b in [("Hình 2.1. Pipeline thực nghiệm và luồng dữ liệu", "Figure 2.1. Experimental pipeline and data flow"), ("Hình 4.1. Domain gap PlantVillage → PlantDoc", "Figure 4.1. Domain gap PlantVillage → PlantDoc"),
             ("Hình 4.2. Chênh lệch macro-F1 so với baseline (RQ2)", "Figure 4.2. Macro-F1 difference vs baseline (RQ2)"), ("Hình 4.3. PV-val so với PD-test cho 9 checkpoint", "Figure 4.3. PV-val vs PD-test for 9 checkpoints"),
             ("Hình 4.4. Label-budget curve trên PD-test (RQ3)", "Figure 4.4. Label-budget curve on PD-test (RQ3)"),
             ("Bảng 2.1. Dữ liệu PlantVillage qua các bước xử lý", "Table 2.1. PlantVillage data through processing steps"), ("Bảng 2.2. Split PlantVillage v3", "Table 2.2. PlantVillage split v3"),
             ("Bảng 2.3. Split PlantDoc", "Table 2.3. PlantDoc split"), ("Bảng 2.4. Kết quả lập class mapping v2", "Table 2.4. Class mapping v2 results"), ("Bảng 2.5. Luật kỷ luật PD-test", "Table 2.5. PD-test discipline rules"),
             ("Bảng 3.1. Bốn chiến lược augmentation", "Table 3.1. Four augmentation strategies"), ("Bảng 3.2. Cấu hình huấn luyện", "Table 3.2. Training configuration"),
             ("Bảng 3.3. Các đường thích nghi dùng nhãn đích", "Table 3.3. Adaptation paths using target labels"), ("Bảng 4.1. Kết quả sàng lọc Stage A", "Table 4.1. Stage A screening results"),
             ("Bảng 4.2. Domain gap PV-val so với PD-test", "Table 4.2. Domain gap: PV-val vs PD-test"), ("Bảng 4.3. Chênh lệch so với baseline (RQ2)", "Table 4.3. Differences vs baseline (RQ2)"),
             ("Bảng 4.4. PV-val và PD-test của từng checkpoint", "Table 4.4. PV-val and PD-test per checkpoint"), ("Bảng 4.5. Macro-F1 theo số nhãn PlantDoc (RQ3)", "Table 4.5. Macro-F1 by number of PlantDoc labels (RQ3)"),
             ("Bảng 4.6. Số nhãn tối thiểu để vượt zero-shot", "Table 4.6. Minimum labels to exceed zero-shot"), ("Bảng 4.7. Latency CPU (RQ4)", "Table 4.7. CPU latency (RQ4)"),
             ("Bảng 4.8. Zero-shot trên PD-val (phân tích lỗi)", "Table 4.8. Zero-shot on PD-val (error analysis)"), ("Bảng 4.9. Tóm tắt câu trả lời cho các câu hỏi nghiên cứu", "Table 4.9. Summary of answers to the research questions"),
             ("Bảng A.1. Class mapping v2", "Table A.1. Class mapping v2"), ("Bảng B.1. Nhật ký mở khóa PD-test", "Table B.1. PD-test unlock log"), ("Bảng C.1. Notebook và artifact", "Table C.1. Notebooks and artifacts")]:
    assert a in s, a; s = s.replace(a, b)
(HERE / "en_front.js").write_text(s, encoding="utf-8")
import re
left = [l for l in s.split("\n") if re.search(r"[ăâđêôơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹ]", l, re.I)]
print("ok; leftover VN lines:", len(left)); [print("  ", l.strip()[:120]) for l in left]
