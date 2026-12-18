"""Assemble the English body (en_part1/2/3.js) into the HCMUTE report structure -> en_body.js"""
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

A = {**arrays("en_part1.js"), **arrays("en_part2.js"), **arrays("en_part3.js")}
c1, c2, c3, c4, c5 = (blocks(A[k]) for k in ("ch1", "ch2", "ch3", "ch4", "ch5"))

def body(b, k): return b[k]
def h(level, text): return f'  H{level}("{text}"),'

new_text = {
 "approach": '  P("This work is a controlled empirical study. We fixed an evaluation protocol (label space, splits, frozen test set, metrics and decision rule) before running experiments, then compared adaptation strategies under that single protocol. The research methods are: literature review; data auditing and cleaning; independent class mapping by two annotators; model training and evaluation on Kaggle with 3 seeds; and paired statistical testing (bootstrap, McNemar)."),',
 "object": ['  P("The research subjects are:", { noIndent: true }),',
            '  B("CNN classifiers for plant leaf diseases, with an ImageNet-pretrained ResNet-18 as the main backbone;"),',
            '  B("low-cost domain adaptation strategies: augmentation, BatchNorm-statistics adaptation, linear probing, few-label full fine-tuning, and frozen DINOv2 features;"),',
            '  B("two datasets: PlantVillage (source domain) and PlantDoc (target domain)."),'],
 "results_short": ['  P("This work establishes a reproducible PlantVillage → PlantDoc evaluation protocol and answers all four research questions. The domain gap is large: macro-F1 drops from 0.996 to 0.133. Augmentation gives consistent but small gains (+0.056 to +0.076). Frozen DINOv2 features reach 0.351 with 27 labelled images and 0.719 with all 1,489. The contributions are summarized in the Conclusion."),',
                   '  P("The report consists of an Introduction, the Main Content (four chapters) and a Conclusion. Chapter 1 covers the theoretical background. Chapter 2 describes the data and evaluation protocol. Chapter 3 describes the models and adaptation strategies. Chapter 4 reports the results, error analysis and discussion. The appendices list the class mapping, the PD-test unlock log and the artifacts for reproducibility."),'],
 "kl1": ['  P("This chapter covered CNNs and transfer learning, the notion of domain shift, four groups of low-cost adaptation strategies, and the statistical tools for comparing models. Two points carry through the following chapters. First, a near-perfect model on the source domain can still fail on the target domain. Second, conclusions depend strongly on how models are selected and how differences are tested."),'],
 "kl2": ['  P("This chapter fixed the whole evaluation protocol before any experiment: 27 one-to-one classes with kappa 0.971, group-aware PlantVillage splits, stratified PlantDoc splits with PD-test frozen by SHA-256, macro-F1 on the exact subset, and a pre-committed \\"consistent\\" rule. The PD-test discipline rules keep the test set confirmatory: one run, 6 unlocks, all logged."),'],
 "kl3": ['  P("This chapter described ResNet-18 and the shared training configuration, the four augmentation strategies, the two-stage screening–confirmation protocol, and four adaptation paths using target images (BN-adapt, linear probes on three feature types, full fine-tuning). All paths use the same images and label budgets, so the results in Chapter 4 are directly comparable."),'],
 "kl4": ['  P("Table 4.9 summarizes the answers to the research questions.", { noIndent: true }),'],
}

out = []
def add(*lines):
    for x in lines:
        if isinstance(x, list): out.extend(x)
        else: out.append(x)

add("const mo_dau = [", '  H1n("INTRODUCTION"),',
    h(2, "1. Rationale"), body(c1, "1.1"), body(c1, "1.2"),
    h(2, "2. Objectives"), body(c1, "1.3"),
    h(2, "3. Approach and research methods"), new_text["approach"],
    h(3, "3.1. Research subjects"), new_text["object"],
    h(3, "3.2. Scope"), body(c1, "1.4"),
    h(2, "4. Related work and research directions"), body(c2, "2.4"), body(c2, "2.6"),
    h(2, "5. Results achieved"), new_text["results_short"], "];", "")

add("const chuong1 = [", '  H1("MAIN CONTENT"),', '  H1n("CHAPTER 1. THEORETICAL BACKGROUND"),',
    h(2, "1.1. CNNs and transfer learning"), body(c2, "2.1"),
    h(2, "1.2. Domain shift"), body(c2, "2.2"),
    h(2, "1.3. Low-cost adaptation strategies"), body(c2, "2.3"),
    h(3, "1.3.1. Data augmentation"), body(c2, "2.3.1"),
    h(3, "1.3.2. BatchNorm-statistics adaptation"), body(c2, "2.3.2"),
    h(3, "1.3.3. Using few target labels"), body(c2, "2.3.3"),
    h(3, "1.3.4. Self-supervised foundation models"), body(c2, "2.3.4"),
    h(2, "1.4. Evaluation and model selection under domain shift"), body(c2, "2.5"),
    h(2, "1.5. Chapter summary"), new_text["kl1"], "];", "")

add("const chuong2 = [", '  H1("CHAPTER 2. DATA AND EVALUATION PROTOCOL"),',
    h(2, "2.1. Pipeline overview"), body(c3, "3.1"),
    h(2, "2.2. PlantVillage (source domain)"), body(c3, "3.2"),
    h(3, "2.2.1. Duplicates and leaf groups"), body(c3, "3.2.1"),
    h(3, "2.2.2. Train/val/test split"), body(c3, "3.2.2"),
    h(2, "2.3. PlantDoc (target domain)"), body(c3, "3.3"),
    h(2, "2.4. PlantVillage ↔ PlantDoc class mapping"), body(c3, "3.4"),
    h(2, "2.5. Preprocessing"), body(c3, "3.5"),
    h(2, "2.6. Metrics, statistics and decision rule"), body(c3, "3.9"),
    h(2, "2.7. PD-test discipline"), body(c3, "3.10"),
    h(2, "2.8. Chapter summary"), new_text["kl2"], "];", "")

add("const chuong3 = [", '  H1("CHAPTER 3. MODELS AND ADAPTATION STRATEGIES"),',
    h(2, "3.1. Model and source-domain training"), body(c3, "3.6"),
    h(2, "3.2. Two-stage protocol: screening and confirmation"), body(c3, "3.7"),
    h(2, "3.3. Adaptation paths using target images"), body(c3, "3.8"),
    h(3, "3.3.1. BN-adapt (label-free)"), body(c3, "3.8.1"),
    h(3, "3.3.2. Linear probes over label budgets"), body(c3, "3.8.2"),
    h(3, "3.3.3. Full fine-tuning (Stage D)"), body(c3, "3.8.3"),
    h(2, "3.4. Deployment cost measurement"), body(c3, "3.11"),
    h(2, "3.5. Environment and reproducibility"), body(c3, "3.12"),
    h(2, "3.6. Chapter summary"), new_text["kl3"], "];", "")

ch4_titles = {"4.1": "4.1. Strategy screening (Stage A)", "4.2": "4.2. RQ1 — Domain gap", "4.3": "4.3. RQ2 — Augmentation and BN-adapt",
              "4.4": "4.4. PV-val does not rank models for PD-test", "4.5": "4.5. RQ3 — How many PlantDoc labels are needed?",
              "4.6": "4.6. RQ4 (reduced) — CPU inference cost", "4.7": "4.7. Error analysis on PD-val"}
add("const chuong4 = [", '  H1("CHAPTER 4. EXPERIMENTAL RESULTS AND DISCUSSION"),', body(c4, "_pre"))
for k in ["4.1", "4.2", "4.3", "4.4", "4.5", "4.6", "4.7"]: add(h(2, ch4_titles[k]), body(c4, k))
add(h(2, "4.8. Discussion"),
    h(3, "4.8.1. Why augmentation helps only a little"), body(c5, "5.2.1"),
    h(3, "4.8.2. Why the frozen foundation model wins"), body(c5, "5.2.2"),
    h(3, "4.8.3. Implications for model selection"), body(c5, "5.2.3"),
    h(3, "4.8.4. Recommendations for deployment"), body(c5, "5.2.4"),
    h(2, "4.9. Chapter summary"), new_text["kl4"], body(c5, "5.1"), "];", "")

add("const ket_luan = [", '  H1("CONCLUSION"),',
    h(2, "1. Results achieved"), body(c5, "5.5"),
    h(2, "2. Main contributions"), body(c1, "1.5"),
    h(2, "3. Limitations"), body(c5, "5.3"),
    h(2, "4. Future work"), body(c5, "5.4"), "];", "")

js = "\n".join(out)
ren = [("Table 3.1", "@T21"), ("Table 3.2", "@T22"), ("Table 3.3", "@T23"), ("Table 3.4", "@T24"), ("Table 3.8", "@T25"),
       ("Table 3.5", "@T31"), ("Table 3.6", "@T32"), ("Table 3.7", "@T33"), ("Table 5.1", "@T49"),
       ("Figure 3.1", "@F21"), ("Section 3.4", "@S24"), ("Section 3.9", "@S26"), ("Section 3.8", "@S33")]
for a, b in ren: js = js.replace(a, b)
back = {"@T21": "Table 2.1", "@T22": "Table 2.2", "@T23": "Table 2.3", "@T24": "Table 2.4", "@T25": "Table 2.5",
        "@T31": "Table 3.1", "@T32": "Table 3.2", "@T33": "Table 3.3", "@T49": "Table 4.9", "@F21": "Figure 2.1",
        "@S24": "Section 2.4", "@S26": "Section 2.6", "@S33": "Section 3.3"}
for a, b in back.items(): js = js.replace(a, b)
# English figures
figs = [('"fig_pipeline.png", 1919, 1094', '"en_fig_pipeline.png", 1919, 1094'),
        ('"fig1_domain_gap_notitle.png", 2100, 1161', '"en_fig1.png", 2100, 1260'),
        ('"fig4_rq2_deltas_notitle.png", 2280, 808', '"en_fig4.png", 2280, 900'),
        ('"fig2_budget_curve_pd_test_notitle.png", 2160, 1278', '"en_fig2.png", 2160, 1380')]
for a, b in figs:
    assert a in js, a; js = js.replace(a, b)
header = ('const { P, PN, B, N, H1, H1n, H2, H3, table, capT, capF, note, fig } = require("./lib");\n'
          'const SP = require("path").join(__dirname, "/").split("\\\\").join("/");\n\n')
footer = "\nmodule.exports = { mo_dau, chuong1, chuong2, chuong3, chuong4, ket_luan };\n"
(HERE / "en_body.js").write_text(header + js + footer, encoding="utf-8")
import re
print("ok", len(js), "| VN lines left:", sum(1 for l in js.split("\n") if re.search(r"[ăâđêôơưạảấầệộởự]", l, re.I)))
print("refs:", sorted(set(re.findall(r"(?:Table|Figure|Section) \d\.\d", js))))
