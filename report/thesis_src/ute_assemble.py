"""Sắp lại nội dung part1/2/3.js theo cấu trúc báo cáo TLCN của HCMUTE -> ute_body.js"""
import re, pathlib
HERE = pathlib.Path(__file__).parent

def arrays(fname):
    lines = (HERE / fname).read_text(encoding="utf-8").split("\n")
    out, cur, name = {}, None, None
    for ln in lines:
        m = re.match(r"^const (\w+) = \[$", ln)
        if m:
            name, cur = m.group(1), []
            continue
        if cur is not None:
            if ln == "];":
                out[name] = cur; cur = None
            else:
                cur.append(ln)
    return out

def blocks(lines):
    """chia mảng thành các khối theo dòng heading; key = chữ số đầu heading (vd '2.3.1')"""
    res, key = {}, "_pre"
    res[key] = []
    for ln in lines:
        m = re.match(r'^\s+H[123]n?\("([\d.]+)', ln)
        if m:
            key = m.group(1).rstrip(".")
            res[key] = []
            continue
        if re.match(r'^\s+H1n?\(', ln):
            key = "_h1"; res[key] = []; continue
        res[key].append(ln)
    return res

A = {**arrays("part1.js"), **arrays("part2.js"), **arrays("part3.js")}
c1, c2, c3, c4, c5 = (blocks(A[k]) for k in ("ch1", "ch2", "ch3", "ch4", "ch5"))

def body(b, k): return b[k]
def h(level, text): return f'  H{level}("{text}"),'

new_text = {
 "approach": '  P("Tiểu luận là một nghiên cứu thực nghiệm có kiểm soát. Nhóm cố định một protocol đánh giá (label space, split, tập kiểm tra đóng băng, metric và luật kết luận) trước khi chạy thí nghiệm, sau đó so sánh các chiến lược thích nghi trên cùng protocol đó. Phương pháp nghiên cứu gồm: khảo sát tài liệu; phân tích và làm sạch dữ liệu; lập class mapping độc lập bởi hai người; huấn luyện và đánh giá mô hình trên Kaggle với 3 seed; kiểm định thống kê ghép cặp (bootstrap, McNemar)."),',
 "object": ['  P("Đối tượng nghiên cứu gồm:", { noIndent: true }),',
            '  B("mô hình CNN phân loại bệnh lá cây, với ResNet-18 tiền huấn luyện ImageNet là backbone chính;"),',
            '  B("các chiến lược thích nghi miền chi phí thấp: augmentation, thích nghi thống kê BatchNorm, linear probe, full fine-tuning với ít nhãn, và đặc trưng DINOv2 đóng băng;"),',
            '  B("hai bộ dữ liệu: PlantVillage (miền nguồn) và PlantDoc (miền đích)."),'],
 "results_short": ['  P("Tiểu luận xây dựng được một protocol đánh giá PlantVillage → PlantDoc có thể tái lập và trả lời đủ bốn câu hỏi nghiên cứu. Khoảng cách miền rất lớn: macro-F1 giảm từ 0.996 xuống 0.133. Augmentation cải thiện nhất quán nhưng nhỏ (+0.056 đến +0.076). Đặc trưng DINOv2 đóng băng kèm 27 ảnh có nhãn đạt 0.351, và đạt 0.719 khi dùng toàn bộ 1,489 ảnh. Chi tiết đóng góp được tóm tắt ở Phần kết luận."),',
                   '  P("Báo cáo gồm Phần mở đầu, Phần nội dung (bốn chương) và Phần kết luận. Chương 1 trình bày cơ sở lý thuyết. Chương 2 mô tả dữ liệu và protocol đánh giá. Chương 3 mô tả mô hình và các chiến lược thích nghi. Chương 4 báo cáo kết quả, phân tích lỗi và thảo luận. Phụ lục liệt kê class mapping, nhật ký mở khóa PD-test và các artifact để tái lập."),'],
 "kl1": ['  P("Chương này trình bày nền tảng của CNN và transfer learning, khái niệm dịch chuyển miền, bốn nhóm chiến lược thích nghi chi phí thấp, và các công cụ thống kê để so sánh mô hình. Hai điểm được dùng xuyên suốt các chương sau. Thứ nhất, một mô hình gần hoàn hảo trên miền nguồn vẫn có thể thất bại trên miền đích. Thứ hai, kết luận phụ thuộc mạnh vào cách chọn mô hình và cách kiểm định thống kê."),'],
 "kl2": ['  P("Chương này cố định toàn bộ protocol đánh giá trước khi chạy thí nghiệm: 27 lớp ghép 1:1 với kappa 0.971, split PlantVillage theo nhóm lá, split PlantDoc phân tầng với PD-test đóng băng bằng SHA-256, macro-F1 trên exact subset, và luật \\"consistent\\" cam kết trước. Các luật kỷ luật PD-test đảm bảo tập kiểm tra giữ vai trò xác nhận: chỉ một lần chạy, 6 lần mở khóa, tất cả đều có ghi nhật ký."),'],
 "kl3": ['  P("Chương này mô tả ResNet-18 và cấu hình huấn luyện chung, bốn chiến lược augmentation, protocol sàng lọc – xác nhận hai tầng, và bốn đường thích nghi dùng ảnh miền đích (BN-adapt, linear probe trên ba loại đặc trưng, full fine-tuning). Mọi đường dùng cùng tập ảnh và cùng ngân sách nhãn, nên các kết quả ở Chương 4 so sánh trực tiếp được với nhau."),'],
 "kl4": ['  P("Bảng 4.9 tóm tắt câu trả lời cho các câu hỏi nghiên cứu.", { noIndent: true }),'],
}

out = []
def add(*lines):
    for x in lines:
        if isinstance(x, list): out.extend(x)
        else: out.append(x)

add("const mo_dau = [", '  H1n("PHẦN MỞ ĐẦU"),',
    h(2, "1. Tính cấp thiết của đề tài"), body(c1, "1.1"), body(c1, "1.2"),
    h(2, "2. Mục đích của đề tài"), body(c1, "1.3"),
    h(2, "3. Cách tiếp cận và phương pháp nghiên cứu"), new_text["approach"],
    h(3, "3.1. Đối tượng nghiên cứu"), new_text["object"],
    h(3, "3.2. Phạm vi nghiên cứu"), body(c1, "1.4"),
    h(2, "4. Phân tích các công trình và hướng nghiên cứu liên quan"), body(c2, "2.4"), body(c2, "2.6"),
    h(2, "5. Kết quả đạt được"), new_text["results_short"], "];", "")

add("const chuong1 = [", '  H1("PHẦN NỘI DUNG"),', '  H1n("CHƯƠNG 1. CƠ SỞ LÝ THUYẾT"),',
    h(2, "1.1. CNN và transfer learning"), body(c2, "2.1"),
    h(2, "1.2. Dịch chuyển miền"), body(c2, "2.2"),
    h(2, "1.3. Các chiến lược thích nghi chi phí thấp"), body(c2, "2.3"),
    h(3, "1.3.1. Data augmentation"), body(c2, "2.3.1"),
    h(3, "1.3.2. Thích nghi thống kê BatchNorm"), body(c2, "2.3.2"),
    h(3, "1.3.3. Dùng ít nhãn miền đích"), body(c2, "2.3.3"),
    h(3, "1.3.4. Foundation model tự giám sát"), body(c2, "2.3.4"),
    h(2, "1.4. Đánh giá và chọn mô hình dưới dịch chuyển miền"), body(c2, "2.5"),
    h(2, "1.5. Kết luận chương"), new_text["kl1"], "];", "")

add("const chuong2 = [", '  H1("CHƯƠNG 2. DỮ LIỆU VÀ PROTOCOL ĐÁNH GIÁ"),',
    h(2, "2.1. Tổng quan pipeline"), body(c3, "3.1"),
    h(2, "2.2. Dữ liệu PlantVillage (miền nguồn)"), body(c3, "3.2"),
    h(3, "2.2.1. Trùng lặp và nhóm lá"), body(c3, "3.2.1"),
    h(3, "2.2.2. Chia train/val/test"), body(c3, "3.2.2"),
    h(2, "2.3. Dữ liệu PlantDoc (miền đích)"), body(c3, "3.3"),
    h(2, "2.4. Class mapping PlantVillage ↔ PlantDoc"), body(c3, "3.4"),
    h(2, "2.5. Tiền xử lý"), body(c3, "3.5"),
    h(2, "2.6. Metric, thống kê và luật kết luận"), body(c3, "3.9"),
    h(2, "2.7. Kỷ luật PD-test"), body(c3, "3.10"),
    h(2, "2.8. Kết luận chương"), new_text["kl2"], "];", "")

add("const chuong3 = [", '  H1("CHƯƠNG 3. MÔ HÌNH VÀ CÁC CHIẾN LƯỢC THÍCH NGHI"),',
    h(2, "3.1. Mô hình và huấn luyện trên miền nguồn"), body(c3, "3.6"),
    h(2, "3.2. Protocol hai tầng: sàng lọc và xác nhận"), body(c3, "3.7"),
    h(2, "3.3. Các đường thích nghi dùng ảnh miền đích"), body(c3, "3.8"),
    h(3, "3.3.1. BN-adapt (không nhãn)"), body(c3, "3.8.1"),
    h(3, "3.3.2. Linear probe theo ngân sách nhãn"), body(c3, "3.8.2"),
    h(3, "3.3.3. Full fine-tuning (Stage D)"), body(c3, "3.8.3"),
    h(2, "3.4. Đo chi phí triển khai"), body(c3, "3.11"),
    h(2, "3.5. Môi trường và khả năng tái lập"), body(c3, "3.12"),
    h(2, "3.6. Kết luận chương"), new_text["kl3"], "];", "")

ch4_keys = ["4.1", "4.2", "4.3", "4.4", "4.5", "4.6", "4.7"]
ch4_titles = {"4.1": "4.1. Sàng lọc chiến lược (Stage A)", "4.2": "4.2. RQ1 — Khoảng cách miền", "4.3": "4.3. RQ2 — Augmentation và BN-adapt",
              "4.4": "4.4. PV-val không xếp hạng được mô hình cho PD-test", "4.5": "4.5. RQ3 — Cần bao nhiêu nhãn PlantDoc?",
              "4.6": "4.6. RQ4 (rút gọn) — Chi phí suy luận trên CPU", "4.7": "4.7. Phân tích lỗi trên PD-val"}
add("const chuong4 = [", '  H1("CHƯƠNG 4. KẾT QUẢ THỰC NGHIỆM VÀ THẢO LUẬN"),', body(c4, "_pre"))
for k in ch4_keys: add(h(2, ch4_titles[k]), body(c4, k))
add(h(2, "4.8. Thảo luận"),
    h(3, "4.8.1. Vì sao augmentation chỉ giúp được ít"), body(c5, "5.2.1"),
    h(3, "4.8.2. Vì sao foundation model đóng băng thắng"), body(c5, "5.2.2"),
    h(3, "4.8.3. Hệ quả cho việc chọn mô hình"), body(c5, "5.2.3"),
    h(3, "4.8.4. Khuyến nghị cho triển khai"), body(c5, "5.2.4"),
    h(2, "4.9. Kết luận chương"), new_text["kl4"], body(c5, "5.1"), "];", "")

add("const ket_luan = [", '  H1("PHẦN KẾT LUẬN"),',
    h(2, "1. Kết quả đạt được"), body(c5, "5.5"),
    h(2, "2. Đóng góp chính"), body(c1, "1.5"),
    h(2, "3. Hạn chế"), body(c5, "5.3"),
    h(2, "4. Hướng phát triển"), body(c5, "5.4"), "];", "")

js = "\n".join(out)
# ---- đánh số lại bảng / hình / mục (dùng placeholder để không thay chồng)
ren = [("Bảng 3.1", "@T21"), ("Bảng 3.2", "@T22"), ("Bảng 3.3", "@T23"), ("Bảng 3.4", "@T24"), ("Bảng 3.8", "@T25"),
       ("Bảng 3.5", "@T31"), ("Bảng 3.6", "@T32"), ("Bảng 3.7", "@T33"), ("Bảng 5.1", "@T49"),
       ("Hình 3.1", "@F21"), ("Mục 3.4", "@S24"), ("Mục 3.9", "@S26"), ("Mục 3.8", "@S33"), ("Mục 4.7", "Mục 4.7")]
for a, b in ren: js = js.replace(a, b)
back = {"@T21": "Bảng 2.1", "@T22": "Bảng 2.2", "@T23": "Bảng 2.3", "@T24": "Bảng 2.4", "@T25": "Bảng 2.5",
        "@T31": "Bảng 3.1", "@T32": "Bảng 3.2", "@T33": "Bảng 3.3", "@T49": "Bảng 4.9", "@F21": "Hình 2.1",
        "@S24": "Mục 2.4", "@S26": "Mục 2.6", "@S33": "Mục 3.3"}
for a, b in back.items(): js = js.replace(a, b)
js = js.replace("thực nghiệm (Phụ lục C)", "thực nghiệm (Phụ lục C)")
header = ('const { P, PN, B, N, H1, H1n, H2, H3, table, capT, capF, note, fig } = require("./lib");\n'
          'const SP = require("path").join(__dirname, "/").split("\\\\").join("/");\n\n')
footer = "\nmodule.exports = { mo_dau, chuong1, chuong2, chuong3, chuong4, ket_luan };\n"
(HERE / "ute_body.js").write_text(header + js + footer, encoding="utf-8")
print("ok", len(js))
missing = [k for k in ["1.1","1.2","1.3","1.4","1.5"] if k not in c1]
print("missing", missing, sorted(c3.keys()))
