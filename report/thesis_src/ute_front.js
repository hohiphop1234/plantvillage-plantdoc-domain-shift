const fs = require("fs");
const path = require("path");
const { D, runs, P, PN, B, N, H1, H1n, table, note, TEXT_W } = require("./lib");
const { Paragraph, TextRun, AlignmentType, ImageRun, Table, TableRow, TableCell, WidthType, BorderStyle, TableOfContents,
  HorizontalPositionRelativeFrom, VerticalPositionRelativeFrom, TextWrappingType, TabStopType } = D;
const FONT = "Times New Roman";
const here = (f) => path.join(__dirname, f);

// ---- Thông tin chung (ĐIỀN VÀO ĐÂY)
const INFO = {
  truong: "TRƯỜNG ĐẠI HỌC CÔNG NGHỆ KỸ THUẬT THÀNH PHỐ HỒ CHÍ MINH",
  truongNgan: ["Trường Đại học Công nghệ Kỹ thuật", "Thành phố Hồ Chí Minh"],
  khoa: "KHOA ĐÀO TẠO TIÊN TIẾN",
  khoaNgan: "Khoa Đào tạo Tiên tiến",
  tenVN: ["ĐÁNH GIÁ VÀ CẢI THIỆN PHÂN LOẠI BỆNH CÂY TRỒNG", "BẰNG CNN DƯỚI DỊCH CHUYỂN MIỀN:", "TỪ ẢNH PHÒNG THÍ NGHIỆM ĐẾN ĐIỀU KIỆN NGOÀI ĐỒNG"],
  tenVNdong: "Đánh giá và cải thiện phân loại bệnh cây trồng bằng CNN dưới dịch chuyển miền: từ ảnh phòng thí nghiệm đến điều kiện ngoài đồng",
  tenEN: "Evaluating and Improving CNN-Based Plant Disease Classification Under Domain Shift: From Laboratory to Real-Field Conditions",
  gvhd: "[Học hàm, học vị, họ tên GVHD]",
  maMon: "[Mã môn]",
  sv: [["[Họ tên sinh viên 1]", "[MSSV 1]"], ["[Họ tên sinh viên 2]", "[MSSV 2]"]],
  thoiGian: "[dd/mm/2026] – [dd/mm/2026]",
  thangNam: "TP. Hồ Chí Minh, tháng 12, 2026",
};

const C = (text, size, o = {}) => new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: o.before ?? 0, after: o.after ?? 0, line: o.line ?? 300 },
  children: [new TextRun({ text, font: FONT, size, bold: o.bold, italics: o.italics, allCaps: o.caps })] });
const L = (parts, o = {}) => new Paragraph({ alignment: o.align || AlignmentType.LEFT, spacing: { before: o.before ?? 0, after: o.after ?? 60, line: 300 },
  indent: o.indent ? { left: o.indent } : undefined, tabStops: o.tabs,
  children: parts.map(p => typeof p === "string" ? new TextRun({ text: p, font: FONT, size: o.size || 26 }) : new TextRun({ font: FONT, size: o.size || 26, ...p })) });
const nob = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
const noBorders = { top: nob, bottom: nob, left: nob, right: nob, insideHorizontal: nob, insideVertical: nob };

function coverPage(withFrame) {
  const kids = [];
  if (withFrame) {
    kids.push(new Paragraph({ spacing: { after: 0 }, children: [new ImageRun({ type: "jpg", data: fs.readFileSync(here("ute_frame.jpg")),
      transformation: { width: 702, height: 1006 },
      floating: { horizontalPosition: { relative: HorizontalPositionRelativeFrom.PAGE, offset: 432000 },
        verticalPosition: { relative: VerticalPositionRelativeFrom.PAGE, offset: 558000 }, behindDocument: true,
        wrap: { type: TextWrappingType.NONE } } })] }));
  }
  kids.push(
    C("BỘ GIÁO DỤC VÀ ĐÀO TẠO", 26, { bold: true, before: withFrame ? 200 : 0 }),
    C(INFO.truong, 26, { bold: true }),
    C(INFO.khoa, 26, { bold: true, after: 200 }),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 }, children: [new ImageRun({ type: "png", data: fs.readFileSync(here("ute_logo.png")), transformation: { width: 118, height: 150 } })] }),
    C("BÁO CÁO TIỂU LUẬN CHUYÊN NGÀNH", 32, { bold: true, after: 160 }),
    ...INFO.tenVN.map((t, i) => C(t, 28, { bold: true, after: i === INFO.tenVN.length - 1 ? 700 : 40 })),
    L([{ text: "GVHD", bold: true }, { text: "\t:\t", bold: true }, { text: INFO.gvhd, bold: true }], { indent: 1300, tabs: [{ type: TabStopType.LEFT, position: 1100 }, { type: TabStopType.LEFT, position: 1500 }] }),
    L([{ text: "Mã môn", bold: true }, { text: "\t:\t", bold: true }, { text: INFO.maMon, bold: true }], { indent: 1300, after: 200, tabs: [{ type: TabStopType.LEFT, position: 1100 }, { type: TabStopType.LEFT, position: 1500 }] }),
    C("SVTH", 26, { bold: true, after: 120 }),
    ...INFO.sv.map(([n, m]) => L([{ text: n, bold: true }, { text: "\t-\t", bold: true }, { text: m, bold: true }], { indent: 1300, tabs: [{ type: TabStopType.LEFT, position: 3600 }, { type: TabStopType.LEFT, position: 4000 }] })),
    C(INFO.thangNam, 26, { bold: true, before: withFrame ? 2600 : 2900 }),
  );
  return kids;
}

function twoColHeader() {
  const w = [Math.floor(TEXT_W * 0.40), TEXT_W - Math.floor(TEXT_W * 0.40)];
  const cell = (lines, i) => new TableCell({ borders: noBorders, width: { size: w[i], type: WidthType.DXA },
    children: lines.map(([t, b]) => new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 0, line: 260 }, children: [new TextRun({ text: t, font: FONT, size: 24, bold: b })] })) });
  return new Table({ width: { size: TEXT_W, type: WidthType.DXA }, columnWidths: w, borders: noBorders,
    rows: [new TableRow({ children: [
      cell([[INFO.truongNgan[0], true], [INFO.truongNgan[1], true], [INFO.khoaNgan, true]], 0),
      cell([["CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM", true], ["Độc lập – Tự do – Hạnh phúc", true]], 1)] })] });
}

const dots = (n = 1) => Array.from({ length: n }, () => L(["....................................................................................................................................."], { after: 40 }));

function phieu(title, gvLabel, signLabel) {
  return [
    twoColHeader(),
    C(title, 28, { bold: true, before: 360, after: 240 }),
    L([{ text: "Họ và tên sinh viên 1: ", bold: true }, INFO.sv[0][0], "\t", { text: "MSSV: ", bold: true }, INFO.sv[0][1]], { tabs: [{ type: TabStopType.LEFT, position: 5200 }] }),
    L([{ text: "Họ và tên sinh viên 2: ", bold: true }, INFO.sv[1][0], "\t", { text: "MSSV: ", bold: true }, INFO.sv[1][1]], { tabs: [{ type: TabStopType.LEFT, position: 5200 }] }),
    L([{ text: "Học phần: ", bold: true }, "Tiểu luận chuyên ngành"]),
    L([{ text: "Tên đề tài: ", bold: true }, INFO.tenVNdong]),
    L([{ text: `${gvLabel}: `, bold: true }, gvLabel.includes("hướng dẫn") ? INFO.gvhd : "[Họ tên giảng viên phản biện]"]),
    L([{ text: "Thời gian thực hiện: ", bold: true }, INFO.thoiGian]),
    L([{ text: "Nhận xét:", bold: true }], { before: 120 }),
    L(["1. Về nội dung đề tài và khối lượng công việc thực hiện:"]), ...dots(3),
    L(["2. Ưu điểm:"]), ...dots(3),
    L(["3. Nhược điểm:"]), ...dots(3),
    L(["4. Đề nghị cho bảo vệ hay không? (chấp thuận hoặc từ chối): ............................................"]),
    L(["5. Đánh giá loại: ...................................................................."]),
    L(["6. Điểm: (số) ........................ (chữ) .............................................................."]),
    L([{ text: "TP. Hồ Chí Minh, ngày ...... tháng ...... năm 2026", italics: true }], { align: AlignmentType.RIGHT, before: 240 }),
    L([{ text: signLabel, bold: true }], { align: AlignmentType.RIGHT, before: 60 }),
    L([{ text: "(ký và ghi rõ họ tên)", italics: true }], { align: AlignmentType.RIGHT }),
  ];
}

const bia = coverPage(true);
const biaPhu = coverPage(false);
const phieuGVHD = phieu("PHIẾU NHẬN XÉT CỦA GIẢNG VIÊN HƯỚNG DẪN", "Giảng viên hướng dẫn", "GIẢNG VIÊN HƯỚNG DẪN");
const phieuPB = phieu("PHIẾU NHẬN XÉT CỦA GIẢNG VIÊN PHẢN BIỆN", "Giảng viên phản biện", "GIẢNG VIÊN PHẢN BIỆN");

const loiCamOn = [
  H1n("LỜI CẢM ƠN"),
  P(`Nhóm xin chân thành cảm ơn ${INFO.gvhd}, giảng viên hướng dẫn học phần Tiểu luận chuyên ngành, đã tận tình định hướng và góp ý trong suốt quá trình thực hiện đề tài. [Nhóm bổ sung lời cảm ơn khác nếu cần.]`),
  P("Do thời gian và nguồn lực tính toán còn hạn chế, báo cáo khó tránh khỏi thiếu sót. Nhóm kính mong nhận được nhận xét và góp ý của quý thầy cô để tiếp tục hoàn thiện đề tài."),
  L(["Sinh viên thực hiện"], { align: AlignmentType.RIGHT, before: 240 }),
  ...INFO.sv.map(([n, m]) => L([`${n} – ${m}`], { align: AlignmentType.RIGHT })),
];

const deCuong = [
  twoColHeader(),
  C("ĐỀ CƯƠNG TIỂU LUẬN CHUYÊN NGÀNH", 28, { bold: true, before: 360, after: 240 }),
  L([{ text: "Họ và tên sinh viên 1: ", bold: true }, INFO.sv[0][0], "\t", { text: "MSSV: ", bold: true }, INFO.sv[0][1]], { tabs: [{ type: TabStopType.LEFT, position: 5200 }] }),
  L([{ text: "Họ và tên sinh viên 2: ", bold: true }, INFO.sv[1][0], "\t", { text: "MSSV: ", bold: true }, INFO.sv[1][1]], { tabs: [{ type: TabStopType.LEFT, position: 5200 }] }),
  L([{ text: "Chuyên ngành: ", bold: true }, "..............................................", "\t", { text: "Lớp: ", bold: true }, "............................"], { tabs: [{ type: TabStopType.LEFT, position: 5200 }] }),
  L([{ text: "Thời gian làm tiểu luận: ", bold: true }, INFO.thoiGian]),
  L([{ text: "Tên đề tài: ", bold: true }, INFO.tenVNdong]),
  L([{ text: "Giảng viên hướng dẫn: ", bold: true }, INFO.gvhd]),
  L([{ text: "NHIỆM VỤ CỦA TIỂU LUẬN", bold: true }], { before: 160 }),
  L([{ text: "1. Lý thuyết", bold: true }]),
  B("Khảo sát CNN, transfer learning và khái niệm dịch chuyển miền trong phân loại bệnh cây."),
  B("Tìm hiểu các chiến lược thích nghi chi phí thấp: data augmentation, thích nghi thống kê BatchNorm, linear probe, fine-tuning với ít nhãn và foundation model (DINOv2)."),
  B("Tìm hiểu các phương pháp đánh giá và kiểm định thống kê: macro-F1, bootstrap ghép cặp, McNemar, Kendall τ, Cohen's kappa."),
  L([{ text: "2. Thực nghiệm", bold: true }]),
  B("Phân tích và làm sạch PlantVillage và PlantDoc; lập class mapping 27 lớp độc lập bởi hai người; chia dữ liệu chống rò rỉ; đóng băng tập kiểm tra PlantDoc bằng SHA-256."),
  B("Huấn luyện ResNet-18 với 4 chiến lược augmentation theo protocol sàng lọc – xác nhận, 3 seed."),
  B("Thực hiện BN-adapt, linear probe trên đặc trưng CNN và DINOv2 theo 8 mức ngân sách nhãn, và full fine-tuning với 6 mức ngân sách."),
  L([{ text: "3. Đánh giá và phân tích kết quả", bold: true }]),
  B("Đánh giá một lần trên tập kiểm tra PlantDoc, có ghi nhật ký; kiểm định thống kê theo luật đã cam kết trước."),
  B("Phân tích lỗi, đo latency CPU của ba kiến trúc, tổng hợp hình và bảng, xác định giới hạn của nghiên cứu."),
];

const outline = [
  ["PHẦN MỞ ĐẦU", 0], ["1. Tính cấp thiết của đề tài", 1], ["2. Mục đích của đề tài", 1], ["3. Cách tiếp cận và phương pháp nghiên cứu", 1],
  ["3.1. Đối tượng nghiên cứu", 2], ["3.2. Phạm vi nghiên cứu", 2], ["4. Phân tích các công trình và hướng nghiên cứu liên quan", 1], ["5. Kết quả đạt được", 1],
  ["PHẦN NỘI DUNG", 0], ["CHƯƠNG 1. CƠ SỞ LÝ THUYẾT", 0], ["1.1. CNN và transfer learning", 1], ["1.2. Dịch chuyển miền", 1], ["1.3. Các chiến lược thích nghi chi phí thấp", 1], ["1.4. Đánh giá và chọn mô hình dưới dịch chuyển miền", 1], ["1.5. Kết luận chương", 1],
  ["CHƯƠNG 2. DỮ LIỆU VÀ PROTOCOL ĐÁNH GIÁ", 0], ["2.1. Tổng quan pipeline", 1], ["2.2. Dữ liệu PlantVillage (miền nguồn)", 1], ["2.3. Dữ liệu PlantDoc (miền đích)", 1], ["2.4. Class mapping PlantVillage ↔ PlantDoc", 1], ["2.5. Tiền xử lý", 1], ["2.6. Metric, thống kê và luật kết luận", 1], ["2.7. Kỷ luật PD-test", 1], ["2.8. Kết luận chương", 1],
  ["CHƯƠNG 3. MÔ HÌNH VÀ CÁC CHIẾN LƯỢC THÍCH NGHI", 0], ["3.1. Mô hình và huấn luyện trên miền nguồn", 1], ["3.2. Protocol hai tầng: sàng lọc và xác nhận", 1], ["3.3. Các đường thích nghi dùng ảnh miền đích", 1], ["3.4. Đo chi phí triển khai", 1], ["3.5. Môi trường và khả năng tái lập", 1], ["3.6. Kết luận chương", 1],
  ["CHƯƠNG 4. KẾT QUẢ THỰC NGHIỆM VÀ THẢO LUẬN", 0], ["4.1. Sàng lọc chiến lược (Stage A)", 1], ["4.2. RQ1 — Khoảng cách miền", 1], ["4.3. RQ2 — Augmentation và BN-adapt", 1], ["4.4. PV-val không xếp hạng được mô hình cho PD-test", 1], ["4.5. RQ3 — Cần bao nhiêu nhãn PlantDoc?", 1], ["4.6. RQ4 (rút gọn) — Chi phí suy luận trên CPU", 1], ["4.7. Phân tích lỗi trên PD-val", 1], ["4.8. Thảo luận", 1], ["4.9. Kết luận chương", 1],
  ["PHẦN KẾT LUẬN", 0], ["TÀI LIỆU THAM KHẢO", 0], ["PHỤ LỤC", 0],
];
const deCuongViet = [
  C("ĐỀ CƯƠNG VIẾT TIỂU LUẬN", 28, { bold: true, after: 60 }),
  C("MỤC LỤC", 26, { bold: true, after: 160 }),
  ...outline.map(([t, lv]) => L([{ text: t, bold: lv === 0 }], { indent: lv * 400, after: 20 })),
];

const keHoach = [
  C("KẾ HOẠCH THỰC HIỆN", 28, { bold: true, after: 80 }),
  C("(Thời gian dự kiến: 15 tuần)", 26, { italics: true, after: 200 }),
  table(["STT", "Thời gian", "Công việc", "Ghi chú"], [
    ["1", "Tuần 1", "Khảo sát bài toán, xác định mục tiêu, câu hỏi nghiên cứu và phạm vi.", ""],
    ["2", "Tuần 2 – 3", "Khảo sát công trình liên quan; kiểm tra PlantVillage và PlantDoc (số ảnh, trùng lặp, nhóm lá).", ""],
    ["3", "Tuần 4 – 5", "Lập class mapping độc lập; chia dữ liệu chống rò rỉ; đóng băng PD-test bằng SHA-256; viết kế hoạch phân tích.", ""],
    ["4", "Tuần 6 – 7", "Xây dựng code huấn luyện, trích đặc trưng, BN-adapt, linear probe, fine-tuning; kiểm thử trên dữ liệu giả.", ""],
    ["5", "Tuần 8 – 9", "Stage A (sàng lọc 4 chiến lược) và Stage B (xác nhận 3 seed) trên Kaggle.", ""],
    ["6", "Tuần 10 – 11", "Trích đặc trưng CNN/DINOv2, BN-adapt, learning curve trên PD-val, full fine-tuning 18 run.", ""],
    ["7", "Tuần 12", "Đánh giá một lần trên PD-test (có nhật ký); kiểm định thống kê.", ""],
    ["8", "Tuần 13 – 14", "Phân tích lỗi, đo latency, tổng hợp hình và bảng.", ""],
    ["9", "Tuần 15", "Hoàn thiện báo cáo, đọc chéo, đối chiếu số liệu với artifact.", ""],
  ], [0.6, 1.4, 6, 1], { numCols: false }),
  L([{ text: "TP. Hồ Chí Minh, ngày ...... tháng ...... năm 2026", italics: true }], { align: AlignmentType.RIGHT, before: 240 }),
  L([{ text: "NGƯỜI VIẾT ĐỀ CƯƠNG", bold: true }], { align: AlignmentType.RIGHT }),
  L([{ text: "(ký và ghi rõ họ tên)", italics: true }], { align: AlignmentType.RIGHT, after: 600 }),
  L([{ text: "Ý KIẾN CỦA GIẢNG VIÊN HƯỚNG DẪN", bold: true }], { before: 120 }), ...dots(2),
  L([{ text: "GIẢNG VIÊN HƯỚNG DẪN", bold: true }], { align: AlignmentType.RIGHT, before: 120 }),
  L([{ text: "(ký và ghi rõ họ tên)", italics: true }], { align: AlignmentType.RIGHT }),
];

const mucLuc = [H1("MỤC LỤC"), new TableOfContents("Mục lục", { hyperlink: true, headingStyleRange: "1-3" })];
const dsHinh = [H1("DANH MỤC HÌNH"), ...["Hình 2.1. Pipeline thực nghiệm và luồng dữ liệu", "Hình 4.1. Domain gap PlantVillage → PlantDoc",
  "Hình 4.2. Chênh lệch macro-F1 so với baseline (RQ2)", "Hình 4.3. PV-val so với PD-test cho 9 checkpoint", "Hình 4.4. Label-budget curve trên PD-test (RQ3)"].map(t => PN(t))];
const dsBang = [H1("DANH MỤC BẢNG"), ...["Bảng 2.1. Dữ liệu PlantVillage qua các bước xử lý", "Bảng 2.2. Split PlantVillage v3", "Bảng 2.3. Split PlantDoc",
  "Bảng 2.4. Kết quả lập class mapping v2", "Bảng 2.5. Luật kỷ luật PD-test", "Bảng 3.1. Bốn chiến lược augmentation", "Bảng 3.2. Cấu hình huấn luyện",
  "Bảng 3.3. Các đường thích nghi dùng nhãn đích", "Bảng 4.1. Kết quả sàng lọc Stage A", "Bảng 4.2. Domain gap PV-val so với PD-test",
  "Bảng 4.3. Chênh lệch so với baseline (RQ2)", "Bảng 4.4. PV-val và PD-test của từng checkpoint", "Bảng 4.5. Macro-F1 theo số nhãn PlantDoc (RQ3)",
  "Bảng 4.6. Số nhãn tối thiểu để vượt zero-shot", "Bảng 4.7. Latency CPU (RQ4)", "Bảng 4.8. Zero-shot trên PD-val (phân tích lỗi)",
  "Bảng 4.9. Tóm tắt câu trả lời cho các câu hỏi nghiên cứu", "Bảng A.1. Class mapping v2", "Bảng B.1. Nhật ký mở khóa PD-test", "Bảng C.1. Notebook và artifact"].map(t => PN(t))];

module.exports = { INFO, bia, biaPhu, phieuGVHD, phieuPB, loiCamOn, deCuong, deCuongViet, keHoach, mucLuc, dsHinh, dsBang };
