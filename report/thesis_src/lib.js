const fs = require("fs");
const D = require("docx");
const { Paragraph, TextRun, HeadingLevel, AlignmentType, Table, TableRow, TableCell, WidthType, ShadingType,
  BorderStyle, ImageRun, PageBreak } = D;

const FONT = "Times New Roman";
const TEXT_W = 9071; // A4 11906 - left 1701 - right 1134

function runs(text, base = {}) {
  // **bold**, *italic*, `code`
  const out = [];
  const re = /(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), font: FONT, ...base }));
    const t = m[0];
    if (t.startsWith("**")) out.push(new TextRun({ text: t.slice(2, -2), bold: true, font: FONT, ...base }));
    else if (t.startsWith("`")) out.push(new TextRun({ text: t.slice(1, -1), font: "Consolas", size: base.size ? base.size - 4 : 22 }));
    else out.push(new TextRun({ text: t.slice(1, -1), italics: true, font: FONT, ...base }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), font: FONT, ...base }));
  return out;
}

const P = (t, o = {}) => new Paragraph({ children: runs(t), alignment: o.align || AlignmentType.JUSTIFIED,
  indent: o.noIndent ? undefined : { firstLine: 567 }, spacing: { before: 100, after: 120 } });
const PN = (t, o = {}) => new Paragraph({ children: runs(t, o.run || {}), alignment: o.align || AlignmentType.LEFT, spacing: { after: o.after ?? 120, before: o.before ?? 0 } });
const B = (t, lvl = 0) => new Paragraph({ children: runs(t), numbering: { reference: "bul", level: lvl }, alignment: AlignmentType.JUSTIFIED, spacing: { after: 80 } });
const N = (t, ref = "num1") => new Paragraph({ children: runs(t), numbering: { reference: ref, level: 0 }, alignment: AlignmentType.JUSTIFIED, spacing: { after: 80 } });
const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun({ text: t, font: FONT })], pageBreakBefore: true, alignment: AlignmentType.CENTER });
const H1n = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun({ text: t, font: FONT })], alignment: AlignmentType.CENTER });
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun({ text: t, font: FONT })] });
const H3 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_3, children: [new TextRun({ text: t, font: FONT })] });

const border = { style: BorderStyle.SINGLE, size: 4, color: "808080" };
const borders = { top: border, bottom: border, left: border, right: border };

function table(headers, rows, widths, o = {}) {
  const total = widths.reduce((a, b) => a + b, 0);
  const scale = TEXT_W / total;
  const w = widths.map(x => Math.floor(x * scale));
  w[w.length - 1] += TEXT_W - w.reduce((a, b) => a + b, 0);
  const cell = (txt, i, head) => new TableCell({
    borders, width: { size: w[i], type: WidthType.DXA },
    shading: head ? { fill: "E7EBF0", type: ShadingType.CLEAR, color: "auto" } : undefined,
    margins: { top: 50, bottom: 50, left: 90, right: 90 },
    children: [new Paragraph({ children: runs(String(txt), { size: 22, bold: head || undefined }),
      alignment: (i > 0 && o.numCols !== false && /^[−+\-\d.,%~—×\s\/()<≥≤→±]+$/.test(String(txt))) ? AlignmentType.CENTER : AlignmentType.LEFT,
      spacing: { after: 0, line: 260 } })],
  });
  return new Table({
    width: { size: TEXT_W, type: WidthType.DXA }, columnWidths: w,
    rows: [new TableRow({ tableHeader: true, children: headers.map((h, i) => cell(h, i, true)) }),
      ...rows.map(r => new TableRow({ children: r.map((c, i) => cell(c, i, false)) }))],
  });
}

const capT = (t) => new Paragraph({ children: runs(t, { size: 24 }), alignment: AlignmentType.CENTER, spacing: { before: 200, after: 80 }, keepNext: true });
const capF = (t) => new Paragraph({ children: runs(t, { size: 24, italics: true }), alignment: AlignmentType.CENTER, spacing: { before: 60, after: 240 } });
const note = (t) => new Paragraph({ children: runs(t, { size: 22, italics: true }), alignment: AlignmentType.LEFT, spacing: { before: 60, after: 200 } });

function fig(path, wPx, hPx, widthCm = 15.5) {
  const wEmuPx = widthCm / 2.54 * 96; // px at 96 dpi
  const h = wEmuPx * hPx / wPx;
  return new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 120, after: 0 },
    children: [new ImageRun({ type: "png", data: fs.readFileSync(path), transformation: { width: Math.round(wEmuPx), height: Math.round(h) } })] });
}
const blank = () => new Paragraph({ children: [] });
const pb = () => new Paragraph({ children: [new PageBreak()] });
module.exports = { D, FONT, runs, P, PN, B, N, H1, H1n, H2, H3, table, capT, capF, note, fig, blank, pb, TEXT_W };
