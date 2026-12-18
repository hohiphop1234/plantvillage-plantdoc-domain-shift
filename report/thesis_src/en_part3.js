const fs = require("fs");
const { D, P, PN, B, N, H1, H2, H3, table, capT, note } = require("./lib");
const { Paragraph, TextRun, AlignmentType } = D;

const ch5 = [
  H1("CHAPTER 5. DISCUSSION, CONCLUSION AND FUTURE WORK"),
  H2("5.1. Answers to the research questions"),
  capT("**Table 5.1.** Summary of answers to the research questions"),
  table(["RQ", "Answer", "Key figures"], [
    ["RQ1", "The domain gap is very large", "PV-val 0.996 → PD-test 0.133 (baseline)"],
    ["RQ2", "Augmentation yields consistent but small gains; BN-adapt is comparable but has only 1 seed", "S3 +0.076, S1 +0.056 (consistent); BN-adapt +0.062"],
    ["Methodology", "PV-val is saturated and cannot rank models for the target domain", "Kendall τ = −0.028 (p = 0.92)"],
    ["RQ3", "A frozen foundation model with few labels outperforms every CNN path", "DINOv2: 0.351 with 27 labels, 0.719 with 1,489 labels"],
    ["RQ4", "MobileNetV3-Small has the lowest inference cost", "11.1 ms, 6.0 MB (no accuracy on PD yet)"],
  ], [1.6, 3.6, 3.4], { numCols: false }),
  H2("5.2. Discussion"),
  H3("5.2.1. Why augmentation helps only slightly"),
  P("Augmentation turns an image of *a single leaf on a plain background* into variants of itself: rotated, blurred, color-shifted or partially occluded. PlantDoc images differ in ways these transformations cannot produce. They contain grass, soil, human hands and overlapping leaves, and the diseased area occupies a much smaller fraction of the image. The error analysis (Section 4.7) shows that the model often identifies the plant species correctly but the disease incorrectly. This suggests that the disease-discriminative features learned from PlantVillage are tied to capture conditions, not only to symptoms. Field-oriented augmentation (S3) helps more than basic augmentation (S1), as expected. However, both recover less than 10% of the gap."),
  H3("5.2.2. Why the frozen foundation model wins"),
  P("DINOv2 is pretrained with self-supervision on a diverse image collection, so its features are not \"fitted\" to the PlantVillage image style. In contrast, ResNet-18 trained on PlantVillage has specialized its features for plain backgrounds and detached leaves. This is exactly the kind of feature distortion described by Kumar et al. [28]. DINOv2 with 27 labels (0.351) even outperforms CNN full fine-tuning with 216 labels (0.328). The practical implication is that, under a small labeling budget, changing the backbone is far more effective than tuning augmentation on the source domain."),
  H3("5.2.3. Implications for model selection"),
  P("A Kendall τ near 0 and the saturation of PV-val show that source-domain validation is insufficient for model selection under domain shift. A practical workflow should reserve a small validation set from the target domain (such as the 263-image PD-val in this thesis). This set is used to select checkpoints and strategies. The target test set must still be held out for the final evaluation."),
  H3("5.2.4. Deployment recommendations"),
  B("Do not use PlantVillage accuracy as evidence of in-field performance; this figure may be 7 times higher than the actual value."),
  B("When no field labels are available, BN-adapt on unlabeled images is a cheap and useful step (+0.06 macro-F1 in one seed). This result requires further confirmation."),
  B("When a few dozen images can be labeled, use frozen foundation model features with a linear classifier before considering CNN fine-tuning."),
  B("For low-end devices, MobileNetV3-Small gives the lowest latency, but its accuracy on field images was not measured in this thesis."),
  H2("5.3. Limitations"),
  N("**A single domain pair:** PlantDoc is a proxy for field conditions and has only 2,920 images; the conclusions may not generalize to other crops or geographic regions.", "num2"),
  N("**Statistical power:** 3 seeds is the minimum. BN-adapt was run with only 1 seed, so its result is descriptive only. PD-val is small (at least 4 images per class).", "num2"),
  N("**Lower-than-expected results:** zero-shot performance is below the planned reference range of 0.20–0.50 and below the 34.55% reported in a reference report [24]. A pipeline check found no errors, but this gap has not been fully explained.", "num2"),
  N("**Leakage in PlantVillage:** the leaf-group key covers only 3.6% of images, so multiple images of the same leaf in different splits cannot be ruled out. This may slightly inflate PV-val, but it does not affect conclusions measured on PlantDoc.", "num2"),
  N("**Duplicates between the PlantDoc pool and PD-test were not checked** (byte-level and near-duplicate matching). Since PlantDoc was collected from the web, the probability of near-duplicates across splits is not zero.", "num2"),
  N("**Process discipline:** `analysis_plan.md` was signed after the PD-test unlock, although the statistical rules existed beforehand. The PD-test manifest was once lost and was reconstructed (SHA matches); the split script uses unsorted `rglob`, so it is not reproducible if rerun.", "num2"),
  N("**Scope of RQ4:** the training of EfficientNet-B0 and MobileNetV3-Small was cut; only inference cost is available. Per-class F1 and Grad-CAM on PD-test are not yet available.", "num2"),
  H2("5.4. Future work"),
  B("Extend to a second domain pair, e.g., PlantVillage (apple) → Plant Pathology 2020 (FGVC), to test generality."),
  B("Run BN-adapt and other unlabeled adaptation strategies (DANN [12], self-training) with the full 3 seeds."),
  B("Select checkpoints by PD-val instead of PV-val and compare the two selection methods directly."),
  B("Lightly fine-tune the foundation model (only the last few layers or with adapters) using few labels."),
  B("Complete Stage C (EfficientNet-B0, MobileNetV3-Small) to obtain a full accuracy–cost trade-off."),
  B("Analyze per-class F1, the confusion matrix and Grad-CAM on PD-test from saved predictions, without any further unlock."),
  H2("5.5. Conclusion"),
  P("Under a fixed PlantVillage → PlantDoc protocol with a public class mapping, a frozen PD-test and an unlock log, this thesis shows that a CNN that is near-perfect on laboratory-style images loses most of its performance on field images (0.996 → 0.133 macro-F1). Strategies that use no target labels (augmentation, BN-adapt) yield consistent but small gains. In contrast, a very small number of target labels combined with frozen foundation model features delivers most of the improvement. Only 27 labeled images reach 0.351, and all 1,489 images reach 0.719. The thesis also shows that source-domain validation is insufficient for model selection under domain shift."),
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
  "M. Goel, \"Using transfer learning to adapt MobileNet for general plant disease detection on irregular images,\" Stanford University, CS231N project report (n.d.). [Online]. Available: https://cs231n.stanford.edu/papers/text_file_840487688-CS_231N_Project_Final_Writeup.pdf",
  "F. Pedregosa et al., \"Scikit-learn: Machine learning in Python,\" Journal of Machine Learning Research, vol. 12, pp. 2825–2830, 2011.",
  "A. Paszke et al., \"PyTorch: An imperative style, high-performance deep learning library,\" in Proc. NeurIPS, 2019.",
  "Z. Zhong, L. Zheng, G. Kang, S. Li, and Y. Yang, \"Random erasing data augmentation,\" in Proc. AAAI, 2020, pp. 13001–13008.",
  "A. Kumar, A. Raghunathan, R. Jones, T. Ma, and P. Liang, \"Fine-tuning can distort pretrained features and underperform out-of-distribution,\" in Proc. ICLR, 2022.",
];
const refs = [H1("REFERENCES"),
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
  H1("APPENDIX A. CLASS MAPPING V2"),
  capT("**Table A.1.** The 27 PlantVillage classes mapped 1:1 to PlantDoc (n_pv: number of original PV images; n_pd: number of PD images)"),
  table(["PlantVillage class", "PlantDoc class", "Type", "n_pv", "n_pd"], rows, [3.6, 2.8, 1.3, 0.8, 0.8], { numCols: true }),
  P(`Excluded PlantVillage classes (${excl.length}): ${excl.join("; ")}. The PlantDoc class \`Tomato_two_spotted_spider_mites_leaf\` (2 images) was excluded because it has too few images for stratification.`, { noIndent: true, align: AlignmentType.LEFT }),
  H1("APPENDIX B. PD-TEST UNLOCK LOG"),
  capT("**Table B.1.** Contents of `test_unlock_log.md` (notebook A1, a single run, 28/11/2026 Vietnam time)"),
  table(["Stage", "Model", "Reason", "Recorded result"], [
    ["B", "S0_baseline (3 seeds)", "RQ1/RQ2 confirmatory", "acc 0.1450 · macro-F1 0.1335 (exact, mean of 3 seeds)"],
    ["B", "S1_basic_aug (3 seeds)", "RQ1/RQ2 confirmatory", "acc 0.2087 · macro-F1 0.1896 (exact, mean of 3 seeds)"],
    ["B", "S3_field_aug (3 seeds)", "RQ1/RQ2 confirmatory", "acc 0.2230 · macro-F1 0.2091 (exact, mean of 3 seeds)"],
    ["E+", "BNadapt-S0_baseline_s0", "RQ2 BN-adapt (zero label)", "acc 0.1732 · macro-F1 0.1795 (exact)"],
    ["E/E+", "linear probe cnn, cnn_bn, dinov2", "RQ3 learning curve", "budget_curve_*_pd_test.csv"],
    ["D", "18 full FT checkpoints", "RQ3 full FT", "budget_curve_fullft_pd_test.csv"],
  ], [0.8, 2.6, 2.2, 3.4], { numCols: false }),
  note("6 unlocks in total. The date in the original log is 27/11/2026 in Kaggle's UTC time. Run by: Member A."),
  H1("APPENDIX C. NOTEBOOKS AND ARTIFACTS FOR REPRODUCIBILITY"),
  capT("**Table C.1.** Notebooks (Kaggle, private) and main artifacts"),
  table(["Name", "Content", "Notes"], [
    ["05_make_pv_split", "PlantVillage split v3", "pv_split.csv SHA `26375d94…`"],
    ["06c_reconstruct_pd_test_manifest", "reconstruct the PD-test manifest", "SHA matches `897f21bb…`; Member A only"],
    ["b1-stage-a-screening v2", "Stage A, 4 runs", "~3.4 GPU-h; survivors S1, S3"],
    ["b2-stage-b-confirmation v1", "Stage B, 6 runs + 3 seed-0 checkpoints", "13,735 s"],
    ["b3-stage-d-e-e-plus-v2", "features, BN-adapt, PD-val probe, Stage D, latency", "8,268 s"],
    ["a1-pd-test-unlock v1", "all PD-test evaluations", "5,135 s; not rerun"],
    ["b4-figures-tables-v2", "figures and tables (CPU)", "from A1, B2, B3 outputs"],
    ["c1-pdval-sanity", "pipeline check on PD-val (CPU)", "does not touch PD-test"],
    ["b-person-training v2 (dataset)", "training and evaluation code", "src/class_list.py mapping v2"],
  ], [3, 3.2, 2.8], { numCols: false }),
  P("Files in the repository recording data provenance and procedures: `DATA_PROVENANCE.md` (sources, versions, SHA-256), `analysis_plan.md` (analysis plan), `test_unlock_log.md` (unlock log), `notebooks/mapping_agreement.md` (mapping agreement), `B_person/CHANGES_v4.3.md` (code changes).", { noIndent: true }),
  H1("TASK ALLOCATION"),
  table(["Member", "Role", "Main tasks"], [
    ["Member A", "Data & Protocol", "data probing, deduplication, PV/PD splits, freezing PD-test, mapping (independent), running B1–B3 on Kaggle, PD-test evaluation (A1), figures and tables, report writing"],
    ["Member B", "Training & Benchmark", "mapping (independent), training and evaluation code, augmentation design, report writing"],
  ], [1.5, 2, 5.5], { numCols: false }),
  note("[The team should review and correct the task allocation table to reflect actual contributions.]"),
];

module.exports = { ch5, refs, appendix };
