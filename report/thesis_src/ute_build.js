// Dựng báo cáo TLCN theo mẫu HCMUTE: node ute_build.js <out.docx>
const fs = require("fs");
const { D } = require("./lib");
const { Document, Packer, Footer, Paragraph, TextRun, AlignmentType, PageNumber, NumberFormat, LevelFormat } = D;
const F = require("./ute_front"), Bd = require("./ute_body"), p1 = require("./part1"), p3 = require("./part3");
const FONT = "Times New Roman";
const page = { size: { width: 11906, height: 16838 }, margin: { top: 1134, bottom: 1134, left: 1701, right: 1134 } };
const footer = () => new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 24 })] })] });
const blankFooter = () => new Footer({ children: [new Paragraph({ children: [] })] });
const sec = (children, o = {}) => ({ properties: { page: o.num ? { ...page, pageNumbers: { start: o.start, formatType: o.num } } : page }, footers: { default: o.num ? footer() : blankFooter() }, children });
const doc = new Document({
  creator: "Nhóm TLCN", title: F.INFO.tenEN,
  styles: {
    default: { document: { run: { font: FONT, size: 26 }, paragraph: { spacing: { line: 360 } } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 28, bold: true, allCaps: true }, paragraph: { spacing: { before: 240, after: 240 }, keepNext: true, outlineLevel: 0, alignment: AlignmentType.CENTER } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 26, bold: true, allCaps: true }, paragraph: { spacing: { before: 240, after: 120 }, keepNext: true, outlineLevel: 1 } },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 26, bold: true }, paragraph: { spacing: { before: 180, after: 100 }, keepNext: true, outlineLevel: 2 } },
    ],
  },
  numbering: { config: [
    { reference: "bul", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 720, hanging: 360 } } } },
      { level: 1, format: LevelFormat.BULLET, text: "–", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 1440, hanging: 360 } } } }] },
    ...["num1", "num2"].map(r => ({ reference: r, levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 720, hanging: 360 } } } }] })),
  ] },
  sections: [
    sec(F.bia), sec(F.biaPhu), sec(F.phieuGVHD), sec(F.phieuPB),
    sec([...F.loiCamOn, ...p1.abstractVN, ...p1.abstractEN], { num: NumberFormat.LOWER_ROMAN, start: 1 }),
    sec(F.deCuong), sec([...F.deCuongViet]), sec(F.keHoach),
    sec([...F.mucLuc, ...F.dsHinh, ...F.dsBang, ...p1.abbr], { num: NumberFormat.LOWER_ROMAN, start: 4 }),
    sec([...Bd.mo_dau, ...Bd.chuong1, ...Bd.chuong2, ...Bd.chuong3, ...Bd.chuong4, ...Bd.ket_luan, ...p3.refs, ...p3.appendix], { num: NumberFormat.DECIMAL, start: 1 }),
  ],
});
Packer.toBuffer(doc).then(b => { fs.writeFileSync(process.argv[2], b); console.log("written", b.length); });
