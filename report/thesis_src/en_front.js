const fs = require("fs");
const path = require("path");
const { D, runs, P, PN, B, N, H1, H1n, table, note, TEXT_W } = require("./lib");
const { Paragraph, TextRun, AlignmentType, ImageRun, Table, TableRow, TableCell, WidthType, BorderStyle, TableOfContents,
  HorizontalPositionRelativeFrom, VerticalPositionRelativeFrom, TextWrappingType, TabStopType } = D;
const FONT = "Times New Roman";
const here = (f) => path.join(__dirname, f);

// ---- Thông tin chung (ĐIỀN VÀO ĐÂY)
const INFO = {
  truong: "HO CHI MINH CITY UNIVERSITY OF TECHNOLOGY AND ENGINEERING",
  truongNgan: ["Ho Chi Minh City University of", "Technology and Engineering"],
  khoa: "FACULTY OF ADVANCED TRAINING",
  khoaNgan: "Faculty of Advanced Training",
  tenVN: ["EVALUATING AND IMPROVING CNN-BASED", "PLANT DISEASE CLASSIFICATION UNDER DOMAIN SHIFT:", "FROM LABORATORY TO REAL-FIELD CONDITIONS"],
  tenVNdong: "Evaluating and Improving CNN-Based Plant Disease Classification Under Domain Shift: From Laboratory to Real-Field Conditions",
  tenEN: "Evaluating and Improving CNN-Based Plant Disease Classification Under Domain Shift: From Laboratory to Real-Field Conditions",
  gvhd: "[Title and full name of supervisor]",
  maMon: "[Course code]",
  sv: [["[Student 1 full name]", "[Student ID 1]"], ["[Student 2 full name]", "[Student ID 2]"]],
  thoiGian: "[dd/mm/2026] – [dd/mm/2026]",
  thangNam: "Ho Chi Minh City, December 2026",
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
    C("MINISTRY OF EDUCATION AND TRAINING", 26, { bold: true, before: withFrame ? 200 : 0 }),
    C(INFO.truong, 26, { bold: true }),
    C(INFO.khoa, 26, { bold: true, after: 200 }),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 }, children: [new ImageRun({ type: "png", data: fs.readFileSync(here("ute_logo.png")), transformation: { width: 118, height: 150 } })] }),
    C("SPECIALIZED ESSAY REPORT", 32, { bold: true, after: 160 }),
    ...INFO.tenVN.map((t, i) => C(t, 28, { bold: true, after: i === INFO.tenVN.length - 1 ? 700 : 40 })),
    L([{ text: "Supervisor", bold: true }, { text: "\t:\t", bold: true }, { text: INFO.gvhd, bold: true }], { indent: 1300, tabs: [{ type: TabStopType.LEFT, position: 1700 }, { type: TabStopType.LEFT, position: 2100 }] }),
    L([{ text: "Course code", bold: true }, { text: "\t:\t", bold: true }, { text: INFO.maMon, bold: true }], { indent: 1300, after: 200, tabs: [{ type: TabStopType.LEFT, position: 1700 }, { type: TabStopType.LEFT, position: 2100 }] }),
    C("Students", 26, { bold: true, after: 120 }),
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
      cell([["SOCIALIST REPUBLIC OF VIETNAM", true], ["Independence – Freedom – Happiness", true]], 1)] })] });
}

const dots = (n = 1) => Array.from({ length: n }, () => L(["....................................................................................................................................."], { after: 40 }));

function phieu(title, gvLabel, signLabel) {
  return [
    twoColHeader(),
    C(title, 28, { bold: true, before: 360, after: 240 }),
    L([{ text: "Student 1: ", bold: true }, INFO.sv[0][0], "\t", { text: "Student ID: ", bold: true }, INFO.sv[0][1]], { tabs: [{ type: TabStopType.LEFT, position: 5200 }] }),
    L([{ text: "Student 2: ", bold: true }, INFO.sv[1][0], "\t", { text: "Student ID: ", bold: true }, INFO.sv[1][1]], { tabs: [{ type: TabStopType.LEFT, position: 5200 }] }),
    L([{ text: "Course: ", bold: true }, "Specialized Essay"]),
    L([{ text: "Topic: ", bold: true }, INFO.tenVNdong]),
    L([{ text: `${gvLabel}: `, bold: true }, gvLabel.includes("Supervisor") ? INFO.gvhd : "[Full name of reviewer]"]),
    L([{ text: "Period: ", bold: true }, INFO.thoiGian]),
    L([{ text: "Comments:", bold: true }], { before: 120 }),
    L(["1. Content of the topic and workload:"]), ...dots(3),
    L(["2. Strengths:"]), ...dots(3),
    L(["3. Weaknesses:"]), ...dots(3),
    L(["4. Recommended for defence? (approve or reject): ............................................"]),
    L(["5. Grade: ...................................................................."]),
    L(["6. Score: (number) ........................ (in words) ......................................................"]),
    L([{ text: "Ho Chi Minh City, ...... / ...... / 2026", italics: true }], { align: AlignmentType.RIGHT, before: 240 }),
    L([{ text: signLabel, bold: true }], { align: AlignmentType.RIGHT, before: 60 }),
    L([{ text: "(signature and full name)", italics: true }], { align: AlignmentType.RIGHT }),
  ];
}

const bia = coverPage(true);
const biaPhu = coverPage(false);
const phieuGVHD = phieu("SUPERVISOR'S EVALUATION FORM", "Supervisor", "SUPERVISOR");
const phieuPB = phieu("REVIEWER'S EVALUATION FORM", "Reviewer", "REVIEWER");

const loiCamOn = [
  H1n("ACKNOWLEDGEMENTS"),
  P(`We sincerely thank ${INFO.gvhd}, supervisor of the Specialized Essay course, for the guidance and feedback throughout this project. [Add further acknowledgements if needed.]`),
  P("Given the limited time and computing resources, this report may still contain shortcomings. We welcome comments from the faculty to improve the work further."),
  L(["Students"], { align: AlignmentType.RIGHT, before: 240 }),
  ...INFO.sv.map(([n, m]) => L([`${n} – ${m}`], { align: AlignmentType.RIGHT })),
];

const deCuong = [
  twoColHeader(),
  C("SPECIALIZED ESSAY PROPOSAL", 28, { bold: true, before: 360, after: 240 }),
  L([{ text: "Student 1: ", bold: true }, INFO.sv[0][0], "\t", { text: "Student ID: ", bold: true }, INFO.sv[0][1]], { tabs: [{ type: TabStopType.LEFT, position: 5200 }] }),
  L([{ text: "Student 2: ", bold: true }, INFO.sv[1][0], "\t", { text: "Student ID: ", bold: true }, INFO.sv[1][1]], { tabs: [{ type: TabStopType.LEFT, position: 5200 }] }),
  L([{ text: "Major: ", bold: true }, "..............................................", "\t", { text: "Class: ", bold: true }, "............................"], { tabs: [{ type: TabStopType.LEFT, position: 5200 }] }),
  L([{ text: "Period: ", bold: true }, INFO.thoiGian]),
  L([{ text: "Topic: ", bold: true }, INFO.tenVNdong]),
  L([{ text: "Supervisor: ", bold: true }, INFO.gvhd]),
  L([{ text: "TASKS", bold: true }], { before: 160 }),
  L([{ text: "1. Theory", bold: true }]),
  B("Review CNNs, transfer learning and domain shift in plant disease classification."),
  B("Study low-cost adaptation strategies: data augmentation, BatchNorm-statistics adaptation, linear probing, few-label fine-tuning and foundation models (DINOv2)."),
  B("Study evaluation and statistical testing: macro-F1, paired bootstrap, McNemar, Kendall τ, Cohen's kappa."),
  L([{ text: "2. Experiments", bold: true }]),
  B("Audit and clean PlantVillage and PlantDoc; build a 27-class mapping independently by two annotators; create leakage-aware splits; freeze the PlantDoc test set with SHA-256."),
  B("Train ResNet-18 with 4 augmentation strategies under a screening–confirmation protocol with 3 seeds."),
  B("Run BN-adapt, linear probes on CNN and DINOv2 features over 8 label budgets, and full fine-tuning over 6 budgets."),
  L([{ text: "3. Evaluation and analysis", bold: true }]),
  B("Evaluate once on the PlantDoc test set with a logged unlock; test statistically under a pre-committed rule."),
  B("Analyse errors, measure CPU latency of three architectures, compile figures and tables, and state limitations."),
];

const outline = [
  ["INTRODUCTION", 0], ["1. Rationale", 1], ["2. Objectives", 1], ["3. Approach and research methods", 1],
  ["3.1. Research subjects", 2], ["3.2. Scope", 2], ["4. Related work and research directions", 1], ["5. Results achieved", 1],
  ["MAIN CONTENT", 0], ["CHAPTER 1. THEORETICAL BACKGROUND", 0], ["1.1. CNNs and transfer learning", 1], ["1.2. Domain shift", 1], ["1.3. Low-cost adaptation strategies", 1], ["1.4. Evaluation and model selection under domain shift", 1], ["1.5. Chapter summary", 1],
  ["CHAPTER 2. DATA AND EVALUATION PROTOCOL", 0], ["2.1. Pipeline overview", 1], ["2.2. PlantVillage (source domain)", 1], ["2.3. PlantDoc (target domain)", 1], ["2.4. PlantVillage ↔ PlantDoc class mapping", 1], ["2.5. Preprocessing", 1], ["2.6. Metrics, statistics and decision rule", 1], ["2.7. PD-test discipline", 1], ["2.8. Chapter summary", 1],
  ["CHAPTER 3. MODELS AND ADAPTATION STRATEGIES", 0], ["3.1. Model and source-domain training", 1], ["3.2. Two-stage protocol: screening and confirmation", 1], ["3.3. Adaptation paths using target images", 1], ["3.4. Deployment cost measurement", 1], ["3.5. Environment and reproducibility", 1], ["3.6. Chapter summary", 1],
  ["CHAPTER 4. EXPERIMENTAL RESULTS AND DISCUSSION", 0], ["4.1. Strategy screening (Stage A)", 1], ["4.2. RQ1 — Domain gap", 1], ["4.3. RQ2 — Augmentation and BN-adapt", 1], ["4.4. PV-val does not rank models for PD-test", 1], ["4.5. RQ3 — How many PlantDoc labels are needed?", 1], ["4.6. RQ4 (reduced) — CPU inference cost", 1], ["4.7. Error analysis on PD-val", 1], ["4.8. Discussion", 1], ["4.9. Chapter summary", 1],
  ["CONCLUSION", 0], ["REFERENCES", 0], ["APPENDICES", 0],
];
const deCuongViet = [
  C("REPORT OUTLINE", 28, { bold: true, after: 60 }),
  C("CONTENTS", 26, { bold: true, after: 160 }),
  ...outline.map(([t, lv]) => L([{ text: t, bold: lv === 0 }], { indent: lv * 400, after: 20 })),
];

const keHoach = [
  C("WORK PLAN", 28, { bold: true, after: 80 }),
  C("(Planned duration: 15 weeks)", 26, { italics: true, after: 200 }),
  table(["No.", "Time", "Task", "Notes"], [
    ["1", "Week 1", "Define the problem, objectives, research questions and scope.", ""],
    ["2", "Weeks 2 – 3", "Review related work; audit PlantVillage and PlantDoc (counts, duplicates, leaf groups).", ""],
    ["3", "Weeks 4 – 5", "Build the class mapping independently; create leakage-aware splits; freeze PD-test with SHA-256; write the analysis plan.", ""],
    ["4", "Weeks 6 – 7", "Implement training, feature extraction, BN-adapt, linear probing and fine-tuning; test on synthetic data.", ""],
    ["5", "Weeks 8 – 9", "Stage A (screening 4 strategies) and Stage B (confirmation, 3 seeds) on Kaggle.", ""],
    ["6", "Weeks 10 – 11", "Extract CNN/DINOv2 features, BN-adapt, PD-val learning curves, 18 full fine-tuning runs.", ""],
    ["7", "Weeks 12", "Single logged evaluation on PD-test; statistical testing.", ""],
    ["8", "Weeks 13 – 14", "Error analysis, latency measurement, figures and tables.", ""],
    ["9", "Weeks 15", "Finalize the report; cross-read; check every number against the artifacts.", ""],
  ], [0.6, 1.4, 6, 1], { numCols: false }),
  L([{ text: "Ho Chi Minh City, ...... / ...... / 2026", italics: true }], { align: AlignmentType.RIGHT, before: 240 }),
  L([{ text: "PROPOSAL AUTHORS", bold: true }], { align: AlignmentType.RIGHT }),
  L([{ text: "(signature and full name)", italics: true }], { align: AlignmentType.RIGHT, after: 600 }),
  L([{ text: "SUPERVISOR'S COMMENTS", bold: true }], { before: 120 }), ...dots(2),
  L([{ text: "SUPERVISOR", bold: true }], { align: AlignmentType.RIGHT, before: 120 }),
  L([{ text: "(signature and full name)", italics: true }], { align: AlignmentType.RIGHT }),
];

const mucLuc = [H1("TABLE OF CONTENTS"), new TableOfContents("Contents", { hyperlink: true, headingStyleRange: "1-3" })];
const dsHinh = [H1("LIST OF FIGURES"), ...["Figure 2.1. Experimental pipeline and data flow", "Figure 4.1. Domain gap PlantVillage → PlantDoc",
  "Figure 4.2. Macro-F1 difference vs baseline (RQ2)", "Figure 4.3. PV-val vs PD-test for 9 checkpoints", "Figure 4.4. Label-budget curve on PD-test (RQ3)"].map(t => PN(t))];
const dsBang = [H1("LIST OF TABLES"), ...["Table 2.1. PlantVillage data through processing steps", "Table 2.2. PlantVillage split v3", "Table 2.3. PlantDoc split",
  "Table 2.4. Class mapping v2 results", "Table 2.5. PD-test discipline rules", "Table 3.1. Four augmentation strategies", "Table 3.2. Training configuration",
  "Table 3.3. Adaptation paths using target labels", "Table 4.1. Stage A screening results", "Table 4.2. Domain gap: PV-val vs PD-test",
  "Table 4.3. Differences vs baseline (RQ2)", "Table 4.4. PV-val and PD-test per checkpoint", "Table 4.5. Macro-F1 by number of PlantDoc labels (RQ3)",
  "Table 4.6. Minimum labels to exceed zero-shot", "Table 4.7. CPU latency (RQ4)", "Table 4.8. Zero-shot on PD-val (error analysis)",
  "Table 4.9. Summary of answers to the research questions", "Table A.1. Class mapping v2", "Table B.1. PD-test unlock log", "Table C.1. Notebooks and artifacts"].map(t => PN(t))];

module.exports = { INFO, bia, biaPhu, phieuGVHD, phieuPB, loiCamOn, deCuong, deCuongViet, keHoach, mucLuc, dsHinh, dsBang };
