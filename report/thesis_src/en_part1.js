const { D, P, PN, B, N, H1, H1n, H2, H3, table, capT, capF, note, blank, pb } = require("./lib");
const { Paragraph, TextRun, AlignmentType, TableOfContents } = D;
const T = (text, size, o = {}) => new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: o.after ?? 120, before: o.before ?? 0 },
  children: [new TextRun({ text, font: "Times New Roman", size, bold: o.bold, italics: o.italics })] });

const cover = [
  T("[UNIVERSITY NAME]", 28, { bold: true }),
  T("[FACULTY NAME]", 28, { bold: true, after: 1400 }),
  T("SPECIALIZATION THESIS", 36, { bold: true, after: 600 }),
  T("EVALUATING AND IMPROVING CNN-BASED PLANT DISEASE CLASSIFICATION UNDER DOMAIN SHIFT: FROM LABORATORY TO REAL-FIELD CONDITIONS", 30, { bold: true, after: 300 }),
  T("ĐÁNH GIÁ VÀ CẢI THIỆN PHÂN LOẠI BỆNH CÂY TRỒNG BẰNG CNN DƯỚI DỊCH CHUYỂN MIỀN: TỪ ẢNH PHÒNG THÍ NGHIỆM ĐẾN ĐIỀU KIỆN NGOÀI ĐỒNG", 26, { italics: true, after: 1400 }),
  PN("Supervisor:      [Supervisor's full name]", { align: AlignmentType.LEFT, run: { size: 26 }, before: 0 }),
  PN("Students:         [Full name of Member A] — [Student ID]", { align: AlignmentType.LEFT, run: { size: 26 } }),
  PN("                       [Full name of Member B] — [Student ID]", { align: AlignmentType.LEFT, run: { size: 26 }, after: 1600 }),
  T("Ho Chi Minh City, December 2026", 26, { italics: true }),
];

const thanks = [
  H1n("ACKNOWLEDGEMENTS"),
  P("[The team will add acknowledgements to the supervisor, the faculty and everyone who supported the work on this thesis.]"),
];

const abstractVN = [
  H1("TÓM TẮT (Vietnamese abstract)"),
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
  H1("TABLE OF CONTENTS"),
  new TableOfContents("Table of Contents", { hyperlink: true, headingStyleRange: "1-3" }),
];

const lists = [
  H1("LIST OF TABLES"),
  ...["Table 3.1. PlantVillage data across processing steps", "Table 3.2. PlantVillage v3 split", "Table 3.3. PlantDoc split",
    "Table 3.4. Results of building class mapping v2", "Table 3.5. Four augmentation strategies", "Table 3.6. Training configuration",
    "Table 3.7. Adaptation paths using target labels", "Table 3.8. PD-test discipline rules",
    "Table 4.1. Stage A screening results", "Table 4.2. Domain gap: PV-val versus PD-test", "Table 4.3. Differences from the baseline (RQ2)",
    "Table 4.4. PV-val and PD-test for each checkpoint", "Table 4.5. Macro-F1 by number of PlantDoc labels (RQ3)",
    "Table 4.6. Minimum number of labels to surpass zero-shot", "Table 4.7. CPU latency (RQ4)", "Table 4.8. Zero-shot on PD-val (error analysis)",
    "Table 5.1. Summary of answers to the research questions", "Table A.1. Class mapping v2", "Table B.1. PD-test unlock log", "Table C.1. Notebooks and artifacts"].map(t => PN(t)),
  H1("LIST OF FIGURES"),
  ...["Figure 3.1. Experimental pipeline and data flow", "Figure 4.1. Domain gap PlantVillage → PlantDoc",
    "Figure 4.2. Macro-F1 difference from the baseline (RQ2)", "Figure 4.3. PV-val versus PD-test for 9 checkpoints",
    "Figure 4.4. Label-budget curve on PD-test (RQ3)"].map(t => PN(t)),
];

const abbr = [
  H1("LIST OF ABBREVIATIONS"),
  table(["Abbreviation", "Meaning"], [
    ["PV", "PlantVillage — source domain (laboratory-like images)"],
    ["PD", "PlantDoc — target domain (field images, a proxy for real-field conditions)"],
    ["CNN", "Convolutional Neural Network"],
    ["BN", "Batch Normalization"],
    ["BN-adapt", "BatchNorm statistics adaptation on unlabelled target images"],
    ["FT", "Fine-tuning"],
    ["LP", "Linear probe — training a linear classifier on frozen features"],
    ["DINOv2", "Meta's self-supervised ViT foundation model (ViT-S/14 variant, frozen)"],
    ["ViT", "Vision Transformer"],
    ["CI", "Confidence interval"],
    ["RQ", "Research question"],
    ["GPU-h", "GPU hours"],
    ["MAD", "Median absolute deviation"],
    ["SHA-256", "Hash function used to freeze and verify data files"],
  ], [1.3, 5]),
];

// ---------------- CHAPTER 1
const ch1 = [
  H1n("CHAPTER 1. INTRODUCTION"),
  H2("1.1. Background"),
  P("Plant diseases cause major losses in agricultural production, and early diagnosis depends on experts who are not always available. Deep learning, especially CNNs, has been proposed as a tool for diagnosis from smartphone leaf photos. Results on PlantVillage [1], the largest public leaf disease dataset, are impressive: Mohanty et al. reached 99.35% accuracy [2], and Ferentinos exceeded 99% [4]."),
  P("These figures come with a caveat. A PlantVillage image shows a single detached leaf on a uniform background under controlled lighting. Field images have cluttered backgrounds, overlapping leaves, and varying lighting and viewing angles. Mohanty et al. reported that accuracy fell to about 31% when the model was tested on images from other sources [2]. Barbedo also showed that differences in acquisition conditions are the main barrier to deploying these models in practice [5]. Such a distribution difference between training and deployment data is called **domain shift**."),
  H2("1.2. Research problem"),
  P("Although the gap between PlantVillage and field images is known, reported figures are hard to compare. Each study uses a different class matching, data split and test set. Many studies select models or hyperparameters on the target-domain test set itself, which makes results overly optimistic. Moreover, very few studies compare *low-cost* adaptation strategies under the same protocol. These are the strategies that a small team without a GPU cluster can realistically apply."),
  P("This thesis asks: under a fixed and strict PlantVillage → PlantDoc protocol, how large is the domain gap, and how much can low-cost adaptation strategies close it?"),
  H2("1.3. Objectives and research questions"),
  P("This thesis answers four research questions:", { noIndent: true }),
  B("**RQ1 — Domain gap:** How much does a CNN trained on PlantVillage degrade when evaluated on PlantDoc, using the same mapped label space?"),
  B("**RQ2 — Adaptation without target labels:** How much do augmentation (basic, CutMix, field-oriented) and BatchNorm statistics adaptation improve performance, and are the gains consistent across seeds?"),
  B("**RQ3 — Target label budget:** How many labelled PlantDoc images are needed to reach a given improvement, using a linear probe, full fine-tuning, or frozen foundation model features?"),
  B("**RQ4 — Deployment cost (reduced):** How do ResNet-18, EfficientNet-B0 and MobileNetV3-Small differ in CPU latency, parameter count and model size?"),
  P("Beyond these four questions, the thesis examines a methodological question: does source-domain validation accuracy predict model rankings on the target domain?"),
  H2("1.4. Scope and definitions"),
  B("**Source domain** is PlantVillage (color variant): single-leaf images on a controlled background. This thesis calls them *laboratory-like* images, without claiming they were verified as laboratory images."),
  B("**Target domain** is PlantDoc (classification version) [3]: web-collected images in field conditions. It is a **proxy** for real-field conditions and does not represent all cultivation conditions."),
  B("**Low-cost** means no large-scale data collection, no training from scratch, and no GPU cluster. All experiments run on Kaggle Notebooks with a T4 GPU."),
  B("The main architecture is ResNet-18 [6]. Training of EfficientNet-B0 and MobileNetV3-Small (Stage C) was cut due to time constraints; RQ4 measures only the inference cost of the three architectures."),
  H2("1.5. Contributions"),
  N("A reproducible PlantVillage → PlantDoc evaluation protocol: a public 27-class class mapping with agreement statistics, a verified image duplicate analysis, a PD-test frozen by SHA-256, and a log of every test set unlock.", "num1"),
  N("Controlled measurement (3 seeds, paired bootstrap, McNemar, a pre-committed decision rule) shows that augmentation gains are consistent but small, recovering less than 10% of the domain gap.", "num1"),
  N("Empirical evidence that PV-val cannot rank models for the target domain (Kendall τ = −0.028). This result directly affects how models are selected for deployment.", "num1"),
  N("A dense label-budget learning curve (8 levels, 30 samplings per level) for three feature types and full fine-tuning. It shows that a frozen foundation model is far more effective than any approach based on CNNs trained on PlantVillage.", "num1"),
  H2("1.6. Thesis structure"),
  P("Chapter 2 presents the theoretical background and related work. Chapter 3 describes the data, class mapping, models, adaptation strategies and evaluation protocol. Chapter 4 reports results for each research question, with an error analysis. Chapter 5 discusses implications, limitations and future work. The appendices list the full class mapping, the PD-test unlock log and the artifacts needed for reproduction."),
];

// ---------------- CHAPTER 2
const ch2 = [
  H1("CHAPTER 2. THEORETICAL BACKGROUND AND RELATED WORK"),
  H2("2.1. CNNs and transfer learning"),
  P("CNNs learn hierarchical image representations: early layers capture edges and textures, while later layers combine them into high-level concepts. ResNet [6] adds shortcut (residual) connections, enabling stable training of deep networks. ResNet-18 has about 11.2 million parameters and is a common backbone for medium-scale tasks. EfficientNet [7] balances depth, width and resolution with a single compound coefficient. MobileNetV3 [8] was designed through architecture search for mobile devices."),
  P("Transfer learning initialises a network from ImageNet-pretrained weights [9] and then fine-tunes it on task data. Kornblith et al. showed that models that perform better on ImageNet generally transfer better [10]. A pretrained model can be used in two ways: a **linear probe** keeps the backbone fixed and learns only a linear classifier on its features; **full fine-tuning** updates all weights. Kumar et al. showed that full fine-tuning can distort pretrained features and underperform a linear probe out of distribution [28]."),
  H2("2.2. Domain shift"),
  P("Let the source domain be the training distribution P_S(x, y) and the target domain be the deployment distribution P_T(x, y). Domain shift occurs when P_S ≠ P_T. A common case is **covariate shift**: the image distribution P(x) changes (background, lighting, resolution) while P(y|x) stays the same. Ben-David et al. proved that the target-domain error is upper-bounded by the sum of three terms [11]:"),
  B("the source-domain error;"),
  B("a measure of the distance between the two domains;"),
  B("the error of the ideal joint classifier for both domains."),
  P("Consequently, a model that is near-perfect on the source domain can still fail on the target domain if the two domains are far apart."),
  P("Classic domain adaptation methods such as DANN [12] learn domain-invariant features through adversarial training. These methods require target data (possibly unlabelled) during training and incur substantial tuning cost. The WILDS benchmark [17] collects many real-world domain shifts and shows that the gap between in-distribution and out-of-distribution performance remains large for most methods."),
  H2("2.3. Low-cost adaptation strategies"),
  H3("2.3.1. Data augmentation"),
  P("Augmentation transforms training images so that the model becomes robust to variations likely at test time. Basic augmentation includes flipping, rotation, random cropping and mild colour changes. mixup [14] linearly blends two images and their labels. CutMix [15] pastes a region of one image onto another and mixes labels in proportion to area. Random erasing [27] erases a random rectangular region to simulate occlusion. For plant disease, *field-oriented* augmentation (blur, perspective distortion, strong colour changes, occlusion) aims to narrow the gap in capture conditions. Augmentation needs no target-domain labels, so its annotation cost is zero."),
  H3("2.3.2. BatchNorm statistics adaptation"),
  P("BatchNorm normalises features using the mean and variance estimated on training data. When the domain changes, these statistics become biased. AdaBN [13] recomputes BatchNorm statistics on unlabelled target-domain data while keeping all other weights unchanged. The method needs neither labels nor backpropagation, only one inference pass over the target images."),
  H3("2.3.3. Using few target-domain labels"),
  P("When a few target-domain images can be labelled, the two cheapest options are a linear probe on pre-extracted features and full fine-tuning with a small label budget. The practical question is how many labels are needed. The answer is expressed as a **learning curve**: target-domain performance as a function of the number of labelled images."),
  H3("2.3.4. Self-supervised foundation models"),
  P("DINOv2 [16] is a family of Vision Transformers trained with self-supervision on a large curated image set. DINOv2 features work well for many tasks without fine-tuning. Because the backbone is frozen, the cost is only one inference pass over the target images plus training a linear classifier. This is a low-cost baseline that every current domain adaptation evaluation should compare against."),
  H2("2.4. Plant disease data and the laboratory–field gap"),
  P("PlantVillage [1] contains about 54,000 leaf images of 14 plant species and 26 diseases, captured on a uniform background; Mohanty et al. organised it into 38 classes (diseases and healthy leaves) [2]. CNN models exceed 99% accuracy on this dataset [2], [4]. PlantDoc [3] was built to reflect real conditions: 2,598 Internet-collected images covering 13 plant species and up to 17 disease types. The public Kaggle classification version used by the team has 2,922 images and 28 classes. PlantDoc images have complex backgrounds, multiple leaves, and inconsistent size and quality."),
  P("Studies transferring from PlantVillage to field images all report large degradation [2], [5]. A recent report trained MobileNetV2 on PlantVillage and tested it zero-shot on PlantDoc, obtaining 34.55% accuracy and 29.88% weighted F1 [24]. These figures are hard to compare directly because of different label spaces, splits, metrics and model selection methods."),
  H2("2.5. Evaluation and model selection under domain shift"),
  P("Gulrajani and Lopez-Paz showed that conclusions about domain generalization methods depend strongly on model selection [18]. Selecting on source-domain validation is the only option that leaks no target information, but it may select wrongly. Selecting on the target test set yields unrealistically optimistic results. Therefore, this thesis clearly separates the role of each dataset (Section 3.9) and directly measures the correlation between rankings on PV-val and PD-test."),
  P("Statistically, comparing two classifiers on the same test set calls for a paired test. McNemar's test [20] considers the samples on which the two classifiers disagree and is recommended when only one test set is available [21]. The bootstrap [19] gives confidence intervals for metric differences without distributional assumptions. Kendall τ [22] measures agreement between two rankings. Cohen's kappa [23] measures agreement between two annotators after excluding chance agreement."),
  H2("2.6. Research gap"),
  P("Within the literature surveyed, the team found no study that jointly evaluates the following strategies for the PlantVillage → PlantDoc pair under a single protocol:"),
  B("training on the source domain only;"),
  B("adaptation through augmentation;"),
  B("BatchNorm statistics adaptation;"),
  B("fine-tuning with few labels;"),
  B("a frozen foundation model, evaluated at the same label budgets."),
  P("Such a protocol must also publish its class mapping, include an image duplicate analysis, use multiple seeds and analyse deployment cost. This thesis aims to fill this gap at the scale of a specialization thesis."),
];

module.exports = { cover, thanks, abstractVN, abstractEN, toc, lists, abbr, ch1, ch2 };
