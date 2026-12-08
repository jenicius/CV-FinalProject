import fs from "node:fs/promises";
import path from "node:path";
import { createHash } from "node:crypto";
import { createRequire } from "node:module";
import { fileURLToPath, pathToFileURL } from "node:url";
import { addEquationFallbacks, equation } from "./math/equation_art.mjs";

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.dirname(here);
const build = path.join(here, ".build");
const modules = process.env.RUNTIME_NODE_MODULES;
const skill = process.env.PRESENTATIONS_SKILL_DIR;
const python = process.env.RUNTIME_PYTHON;
if (!modules || !skill || !python) {
  throw new Error("Set RUNTIME_NODE_MODULES, PRESENTATIONS_SKILL_DIR, and RUNTIME_PYTHON; see README.md.");
}
const require = createRequire(path.join(modules, "_chordedit.cjs"));
const { Presentation, PresentationFile } = await import(pathToFileURL(require.resolve("@oai/artifact-tool")).href);
const { createCanvas } = require("@napi-rs/canvas");
const JSZip = require("jszip");
const sharp = require("sharp");
const container = path.join(skill, "container_tools");
const { makeSpeakerNotesParagraphs, finalizePresentation } = await import(pathToFileURL(path.join(container, "artifact_tool_utils.mjs")).href);
const { defineLayoutSlot, fillLayoutSlot, addSlideNumber } = await import(pathToFileURL(path.join(container, "native_layout_slots.mjs")).href);

const data = JSON.parse(await fs.readFile(path.join(build, "data.json"), "utf8"));
const canvas = createCanvas(1, 1).getContext("2d");
const W = 1280;
const H = 720;
const X = 70;
const BW = 1140;
const C = {
  white: "#FFFFFF", paper: "#F8FAFC", ink: "#1F2937", muted: "#52637A", blue: "#285D93",
  navy: "#142B49", darkNavy: "#0D1B2A", accent: "#3776B6", ice: "#C9DAEC",
  tint: "#EBF2FA", pale: "#F1F5F9", line: "#D4DFEA", grayBar: "#8497AD",
};
const FONT = "Arial";
const OFF = "no_refinement";
const ON = "refinement";
const tex = String.raw;
const centered = { align: "center" };
const centeredInline = { align: "center", display: false };
const researchTitle = "Adaptive Transport Control for\nFacial Attribute Editing with ChordEdit";
const references = [
  ["chord", "[1]", "L. Lu et al.", "ChordEdit: One-Step Low-Energy Transport for Image Editing", "CVPR, 2026", "https://arxiv.org/abs/2602.19083"],
  ["followup", "[2]", "M. Li, J. Moebel, and M. Wang", "Rethinking One-Step Image Editing through ChordEdit: Reproduction, Simplification, and New Insights", "arXiv:2606.14042, 2026", "https://doi.org/10.48550/arXiv.2606.14042"],
  ["clip", "[3]", "A. Radford et al.", "Learning Transferable Visual Models from Natural Language Supervision", "ICML, 2021", "https://proceedings.mlr.press/v139/radford21a.html"],
  ["face", "[4]", "J. Deng, J. Guo, N. Xue, and S. Zafeiriou", "ArcFace: Additive Angular Margin Loss for Deep Face Recognition", "CVPR, 2019", "https://doi.org/10.1109/CVPR.2019.00482"],
  ["celeba", "[5]", "Z. Liu, P. Luo, X. Wang, and X. Tang", "Deep Learning Face Attributes in the Wild", "ICCV, 2015", "https://doi.org/10.1109/ICCV.2015.425"],
  ["sd", "[6]", "A. Sauer, D. Lorenz, A. Blattmann, and R. Rombach", "Adversarial Diffusion Distillation", "ECCV 2024 proceedings, Springer, 2025", "https://doi.org/10.1007/978-3-031-73016-0_6"],
];
const sources = {
  ...Object.fromEntries(references.map(([key, number, authors, title, venue, url]) =>
    [key, number + " " + authors + " " + title + ". " + venue + ". " + url])),
  paper: "Tang, Vo, and Le, project manuscript, reports/paper/main.tex.",
  archive: "Qualitative case selection and verified recovered archives. reports/paper/qualitative_selection.md, docs/chordedit_recovery_checksums.json, manifests/test.jsonl.",
  uncertainty: "Paired bootstrap and per-direction results. reports/paper/appendices/generated_tables.tex, scripts/build_paper_appendix.py.",
  audit: "Audit aggregates and protocol. reports/paper/human_audit_aggregates.json, docs/blinded_audit.md.",
  efficiency: "Benchmark records and offline workload. reports/efficiency/efficiency_*.json, reports/paper/offline_workload.json.",
};
const noLine = { fill: "none", width: 0, style: "solid" };
const position = (left, top, width, height) => ({ left, top, width, height });
const border = (fill = C.line, width = 1) => ({ fill, width, style: "solid" });
const font = (size, options = {}) => ({
  typeface: options.face ?? FONT, fontSize: String(size) + "pt",
  color: options.color ?? C.ink, bold: options.bold ?? false, italic: options.italic ?? false,
  alignment: options.align ?? "left", verticalAlignment: options.vertical ?? "middle",
  wrap: options.wrap ?? "none", insets: options.insets ?? 0,
});
function shape(s, name, x, y, w, h, fill = "none", line = noLine, geometry = "rect") {
  return s.shapes.add({ name, geometry, position: position(x, y, w, h), fill, line });
}
function label(s, value, x, y, w, h, size = 20, options = {}) {
  const text = shape(s, options.name ?? value.slice(0, 75), x, y, w, h, "none", noLine, "textbox");
  text.text = value;
  text.text.style = font(size, options);
  return text;
}
function line(s, name, x, y, w, h = 1, fill = C.line) {
  return shape(s, name, x, y, w, h, fill);
}
function link(s, a, b, from = "right", to = "left", kind = "straight") {
  return s.shapes.connect(a, b, {
    kind, fromSide: from, toSide: to,
    line: border(C.grayBar, 1.6), tail: { type: "triangle", width: "sm", length: "sm" },
  });
}
function node(s, x, y, w, h, heading, caption = "", treatment = "plain") {
  const active = treatment === "active";
  const fill = active ? C.tint : treatment === "frozen" ? C.pale : C.white;
  const box = shape(s, heading, x, y, w, h, fill, border(active ? C.blue : C.line));
  const ink = active ? C.blue : C.ink;
  label(s, heading, x + 7, y + (caption ? 7 : 0), w - 14, caption ? h / 2 : h, 15, {
    align: "center", bold: true, color: ink,
  });
  if (typeof caption === "string" && caption) {
    label(s, caption, x + 4, y + h / 2, w - 8, h / 2 - 4, 14, { align: "center", color: C.muted });
  } else if (caption?.latex) {
    equation(s, heading + " notation", caption.latex, x + 6, y + h * 0.7, w - 12, 14,
      { ...centeredInline, color: C.muted });
  }
  return box;
}
function section(s, value, x, y, w = 500) {
  label(s, value, x, y, w, 27, 15, { bold: true, color: C.blue });
}
function take(s, value, y = 589) {
  line(s, "Takeaway separator", X, y, BW);
  label(s, value, X, y + 13, BW, 58, 20, { bold: true, color: C.blue, wrap: "square", vertical: "top" });
}
function foot(s, value, y = 661) {
  label(s, value, X, y, BW - 62, 25, 13, { color: C.muted });
}
function note(s, cues, keys) {
  s.speakerNotes.text = makeSpeakerNotesParagraphs({ cues, sources: keys.map(key => sources[key]) });
}
function caseCue(key) {
  const c = data.cases[key];
  const variants = Object.values(c.variants).map(v =>
    v.policy + ", " + v.refinement + " (" + v.lambda + ", " + v.tau + "), classifier " +
    (v.attribute_success ? "pass" : "fail") + ", ArcFace " + v.arcface_cosine_sim.toFixed(3));
  return c.sample_id + " (seed " + c.seed + "). Source prompt “" + c.source_prompt +
    "”. Target prompt “" + c.target_prompt + "”. Outputs: " + variants.join(" / ") + ".";
}
function panels(s, key, entries, x, y, side, gap, images) {
  entries.forEach(([variant, caption], i) => {
    const left = x + i * (side + gap);
    const id = key + "-" + variant;
    const bytes = images.get(id);
    if (!bytes) throw new Error("Missing verified experimental asset " + id);
    s.images.add({ name: id, alt: (caption.latex ?? caption) + " for " + data.cases[key].sample_id,
      blob: bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength),
      contentType: "image/png", fit: "contain", position: position(left, y, side, side) });
    if (caption.latex) {
      equation(s, "Timestep for " + id, caption.latex, left, y + side + 20, side, 16, centeredInline);
    } else {
      label(s, caption, left - 5, y + side + 4, side + 10, 30, 14, { align: "center", bold: true });
    }
  });
}
const source = ["source", "Source"];
const defaultPanels = [source, ["direction", "Direction-specific"], ["atc", "ATC"]];

function titleLayouts(deck) {
  const master = deck.masters.add("ChordEdit");
  const cover = deck.layouts.add("Research cover");
  const content = deck.layouts.add("Research content");
  const closing = deck.layouts.add("Research closing");
  for (const layout of [cover, content, closing]) layout.setParentLayoutId(master.id);
  shape(content, "Navy header", 0, 0, W, 101, C.navy);
  line(content, "Header accent", 0, 101, W, 4, C.accent);
  const coverTitle = defineLayoutSlot(cover, {
    name: "Title", type: "title", index: 0, position: position(X, 161, 1125, 226),
    style: font(45, { bold: true, color: C.white, vertical: "top", wrap: "square" }),
  });
  const title = defineLayoutSlot(content, {
    name: "Title", type: "title", index: 0, position: position(X, 16, BW, 67),
    style: font(32, { bold: true, color: C.white }),
  });
  const closeTitle = defineLayoutSlot(closing, {
    name: "Title", type: "title", index: 0, position: position(X, 198, BW, 107),
    style: font(64, { bold: true, color: C.white, align: "center" }),
  });
  addSlideNumber(content, { position: position(1176, 659, 34, 26), style: font(12, { align: "right", color: C.muted }) });
  return { cover, coverTitle, content, title, closing, closeTitle };
}
function newSlide(deck, layout, slot, value) {
  const regular = layout.name === "Research content";
  const s = deck.slides.add({ layoutId: layout.id, background: { fill: regular ? C.paper : C.darkNavy } });
  const title = fillLayoutSlot(s, slot, value);
  if (regular) {
    canvas.font = 'bold 42.6667px Arial';
    const width = canvas.measureText(value).width;
    if (width > 1100) {
      title.text.style = font(Math.max(28, Math.floor((32 * 1100 / width) * 2) / 2), { bold: true, color: C.white });
    }
  }
  return s;
}

function introduction(deck, layout, images) {
  const s = newSlide(deck, layout.cover, layout.coverTitle, researchTitle);
  line(s, "Cover rule", X, 414, 88, 4, C.accent);
  label(s, "Tang Xuan Bac, Vo Gia Huy, and Le Dai King", X, 439, BW, 42, 22, { bold: true, color: C.white });
  label(s, "University of Science, Vietnam National University Ho Chi Minh City", X, 487, BW, 37, 20, { color: C.ice });
  note(s, ["Introduce Adaptive Transport Control as the proposed method for learned ChordEdit parameter selection."], ["paper", "chord"]);

  const o = newSlide(deck, layout.content, layout.title, "Facial Attribute Editing Has Competing Objectives");
  section(o, "What an edit should preserve or change", X, 158, 450);
  const objectives = [
    ["Attribute correctness", "Make the requested change"],
    ["Facial identity", "Preserve the person’s appearance"],
    ["Visual quality", "Avoid severe distortions"],
  ];
  objectives.forEach(([heading, detail], i) => {
    const top = 209 + i * 105;
    label(o, heading, X, top, 395, 34, 22, { bold: true });
    label(o, detail, X, top + 35, 395, 32, 17, { color: C.muted });
  });
  section(o, "Add a smile · Original ChordEdit", 490, 158, 600);
  panels(o, "objectives", [source, ["off", "Refinement off"], ["on", "Refinement on"]], 490, 207, 222, 26, images);
  label(o, "Both outputs show a smile. Refinement reduces bright distortions.", 490, 477, 710, 56, 18,
    { wrap: "square", vertical: "top" });
  take(o, "A successful attribute edit can still change identity or introduce artifacts.");
  note(o, [
    "The requested smile is visible in both edits. Refinement reduces bright distortions around the eyes and teeth, while measured ArcFace cosine drops.",
    "A high identity score can also reflect a weak edit. Slide 14 shows an example.",
    caseCue("objectives"),
  ], ["paper", "archive", "celeba"]);
}

function chordedit(deck, l, images) {
  const s = newSlide(deck, l.content, l.title, "ChordEdit Builds a Source–Target Direction");
  const a = node(s, X, 234, 220, 77, "Noisy source latent", "Shared noise");
  const t = node(s, 370, 172, 330, 75, "Target-prompt prediction", "Frozen predictor", "frozen");
  const c = node(s, 370, 299, 330, 75, "Source-prompt prediction", "Frozen predictor", "frozen");
  const residual = node(s, 785, 234, 420, 77, "Target minus source", "Transport residual", "active");
  link(s, a, t, "right", "left", "elbow");
  link(s, a, c, "right", "left", "elbow");
  link(s, t, residual, "right", "left", "elbow");
  link(s, c, residual, "right", "left", "elbow");
  section(s, "Noising the encoded portrait", X, 411, 515);
  equation(s, "Noisy latent", tex`z_0=E(x),\; z_t=\alpha_t z_0+\sigma_t\epsilon,\;
    \epsilon\sim\mathcal N(0,I)`, X, 477, 556, 23);
  section(s, "One clean-latent estimate per prompt", 655, 411, 555);
  equation(s, "Clean prediction", tex`P_\theta(z_t,t,c)=
    \frac{z_t-\sigma_t\hat{\epsilon}_\theta(z_t,t,c)}{\alpha_t}`, 655, 490, 550, 28);
  shape(s, "Residual equation highlight", X, 551, BW, 91, C.tint);
  equation(s, "Source–target residual", tex`R_\theta(z_0,t)=P_\theta(z_t,t,c_{\mathrm{t}})-P_\theta(z_t,t,c_{\mathrm{s}})`,
    X, 597, BW, 35, centered);
  foot(s, "The frozen SD-Turbo backbone sees the same noisy latent under both prompts [1, 6].");
  note(s, ["E is the frozen VAE encoder. Pθ is a clean-latent estimate formed with the pretrained noise predictor.",
    "Use the same normalized timestep and noise realization under both prompts. The subtraction is target minus source."], ["paper", "chord", "sd"]);

  const p = newSlide(deck, l.content, l.title, "Two Parameters Control ChordEdit’s Edit");
  section(p, "Stabilized transport field", X, 146, 620);
  equation(p, "Stabilized field", tex`\hat u_\theta(z_0;\tau,\delta)=
    \frac{(\tau+\delta)R_\theta(z_0,\tau)+\delta R_\theta(z_0,\tau+\delta)}{\tau+2\delta}`,
    X, 224, 682, 25);
  section(p, "Transport update", X, 305, 620);
  equation(p, "Transport update", tex`z_{\mathrm{tr}}=z_0+\lambda\hat u_\theta(z_0;\tau,\delta)`,
    X, 364, 650, 32);
  const start = node(p, X, 426, 164, 55, "Encoded latent");
  const end = node(p, 511, 426, 186, 55, "Transported latent", "", "active");
  link(p, start, end);
  equation(p, "Transport parameter roles", tex`\lambda\ \text{scales the step},\quad\tau\ \text{sets the timestep}`,
    237, 400, 271, 12, { ...centeredInline, color: C.muted });
  label(p, "Fixed offset", X, 513, 110, 37, 15, { color: C.muted });
  equation(p, "Fixed offset", tex`\delta=0.15`, 186, 532, 99, 16, { display: false });
  label(p, "Original default", 312, 513, 132, 37, 15, { color: C.muted });
  equation(p, "Released default action", tex`(\lambda,\tau)=(1.0,0.75)`, 459, 532, 235, 16, { display: false });
  section(p, "A matched mustache edit", 760, 146, 442);
  panels(p, "timestep", [["early", { latex: tex`\tau=0.65` }], ["late", { latex: tex`\tau=0.75` }]],
    760, 196, 208, 26, images);
  label(p, "Both use", 760, 449, 88, 29, 16);
  equation(p, "Matched strength", "\\lambda=1.0", 851, 464, 103, 16, { display: false });
  label(p, "with refinement on.", 932, 449, 266, 29, 16);
  label(p, "Only the later timestep passes the classifier.", 760, 490, 449, 40, 16,
    { wrap: "square", vertical: "top" });
  take(p, "ATC learns which pair to use for a given portrait and direction.");
  foot(p, "Stabilized field and released default from ChordEdit [1].");
  note(p, [
    "The two residual evaluations are at τ and τ + δ. The released default uses λ = 1.0, τ = 0.75 and δ = 0.15.",
    "The matched comparison fixes λ, the refinement state, seed and prompts. A distinct mustache is visible in the later-timestep result.",
    caseCue("timestep"),
  ], ["paper", "chord", "archive"]);
}

function controller(deck, l) {
  const s = newSlide(deck, l.content, l.title, "Adaptive Transport Control");
  const input1 = node(s, X, 157, 138, 60, "Portrait");
  const input2 = node(s, X, 250, 138, 60, "Edit direction");
  const clip = node(s, 245, 150, 196, 74, "CLIP ViT-B/32", "Frozen, 512-D", "frozen");
  const hot = node(s, 245, 243, 196, 74, "One-hot encoding", "8-D direction");
  const concat = node(s, 477, 195, 146, 77, "Concatenate", "520-D input");
  const mlp = node(s, 658, 195, 157, 77, "Trainable MLP", { latex: tex`128\to128\to6` }, "active");
  const choose = node(s, 850, 195, 154, 77, "Argmax", { latex: tex`(\lambda,\tau)` });
  const edit = node(s, 1039, 195, 171, 77, "ChordEdit", "Frozen generator", "frozen");
  link(s, input1, clip); link(s, input2, hot);
  link(s, clip, concat, "right", "left", "elbow");
  link(s, hot, concat, "right", "left", "elbow");
  link(s, concat, mlp); link(s, mlp, choose); link(s, choose, edit);
  section(s, "Image and direction features", X, 360, 535);
  equation(s, "Controller feature vector", tex`h(x,d)=
    \left[\frac{f_I(x)}{\lVert f_I(x)\rVert_2};\,e_d\right]\in\mathbb R^{520}`,
    X, 444, 535, 27);
  section(s, "Learned action policy", 650, 360, 550);
  equation(s, "Selected action", tex`a^*(x,d)=\operatorname*{arg\,max}_{a\in\mathcal A}\,
    \pi_\psi\!\left(a\mid h(x,d)\right)`, 650, 444, 560, 28);
  section(s, "Six candidate actions", X, 523);
  equation(s, "Action grid", tex`\mathcal A=\{0.5,0.7,1.0\}\times\{0.65,0.75\},
    \qquad |\mathcal A|=6`, 345, 539, 860, 27);
  take(s, "Inference selects one action and runs the frozen editor once.");
  foot(s, "Frozen CLIP image features [3]. ChordEdit supplies the editor [1].");
  note(s, [
    "The projected CLIP ViT-B/32 image embedding is L2 normalized and concatenated with an eight-dimensional one-hot edit direction.",
    "Only the MLP trains. It has two 128-unit hidden layers with ReLU and dropout during training, then six logits. There is no inference-time action search or generator fine-tuning.",
  ], ["paper", "clip", "chord"]);

  const v = newSlide(deck, l.content, l.title, "Every Candidate Receives an Automatic Utility");
  section(v, "Target success", X, 175, 340);
  equation(v, "Target-success indicator", tex`A_i^{(r)}(a)=\mathbf 1\,[\text{threshold met}]`, X, 238, 363, 23);
  label(v, "Frozen attribute classifier [3]", X, 288, 351, 26, 15, { color: C.muted });
  section(v, "Signed confidence margin", 465, 175, 348);
  equation(v, "Margin range", tex`m_i^{(r)}(a)\in[-1,1]`, 465, 238, 348, 25);
  label(v, "Threshold-normalized and clipped", 465, 288, 348, 26, 15, { color: C.muted });
  section(v, "Identity similarity", 855, 175, 354);
  equation(v, "ArcFace similarity", tex`s_i^{(r)}(a)=\phi(x_i)^\top\phi\!\left(y_i^{(r)}(a)\right)`,
    855, 238, 353, 22.5);
  label(v, "ArcFace cosine on valid faces [4]", 855, 288, 354, 26, 15, { color: C.muted });
  shape(v, "Utility equation background", X, 352, BW, 142, C.tint);
  section(v, "Valid-face utility", X + 25, 369, 310);
  equation(v, "Candidate utility", tex`U_i^{(r)}(a)=A_i^{(r)}(a)+0.25\,m_i^{(r)}(a)+
    0.5\,\operatorname{clip}\left(s_i^{(r)}(a),0,1\right)`, X + 25, 438, BW - 50, 32, centered);
  label(v, "Unusable face pair", X, 524, 180, 46, 18, { color: C.muted });
  equation(v, "Utility for an unusable face pair", "-1", 285, 548, 56, 20, { display: false });
  label(v, "Generation failure", 381, 524, 181, 46, 18, { color: C.muted });
  equation(v, "Utility for a generation failure", "-2", 585, 548, 56, 20, { display: false });
  take(v, "The utility is an automatic proxy for candidate quality.");
  equation(v, "Utility notation", tex`i=\text{request},\quad a=\text{action},\quad r\in\{0,1\}`,
    X, 675, 335, 13, { display: false, color: C.muted });
  label(v, "Refinement states are off and on.", 411, 661, 430, 25, 13, { color: C.muted });
  note(v, [
    "For attribute presence, classifier probability at or above the frozen threshold succeeds. For absence, the probability must be strictly below the threshold.",
    "The margin changes sign across the target threshold. It divides the desired-side difference by 1 − threshold for presence or by threshold for absence, then clips to [−1, 1].",
    "ArcFace uses normalized embeddings. No valid cosine is assigned to an unusable pair or a failed generation. The utility has no validation as a model of human preference.",
  ], ["paper", "clip", "face"]);
}

function supervision(deck, l) {
  const s = newSlide(deck, l.content, l.title, "Soft Action Targets Supervise the Controller");
  const stages = [
    ["Generate edits", "6 actions, both states", "plain"],
    ["Score each edit", "Frozen evaluators", "frozen"],
    ["Average utility", "Across both states", "plain"],
    ["Apply softmax", { latex: tex`T=0.25` }, "plain"],
    ["Fit the MLP", "KL matching", "active"],
  ].map(([heading, detail, treatment], i) => node(s, X + 234 * i, 154, 204, 77, heading, detail, treatment));
  stages.slice(1).forEach((stage, i) => link(s, stages[i], stage));
  section(s, "Utility averaged over refinement states", X, 264, 495);
  equation(s, "Average utility", tex`\bar U_i(a)=\frac{U_i^{(0)}(a)+U_i^{(1)}(a)}{2}`, X, 363, 476, 29);
  section(s, "Soft target for each action", 590, 264, 608);
  equation(s, "Soft target", tex`p_i^*(a)=\frac{\exp\bigl(\bar U_i(a)/T\bigr)}
    {\sum_{b\in\mathcal A}\exp\bigl(\bar U_i(b)/T\bigr)}`, 590, 363, 615, 27);
  shape(s, "KL equation highlight", X, 454, BW, 174, C.tint);
  section(s, "Minimize over controller weights", X + 24, 468, 650);
  equation(s, "KL objective", tex`\mathcal L(\psi)=\frac{1}{N}\sum_{i=1}^N
    D_{\mathrm{KL}}\!\left(p_i^*\,\middle\|\,\pi_\psi(\cdot\mid h_i)\right)`,
    X + 24, 551, BW - 48, 34, centered);
  equation(s, "Input to the controller at request i", tex`h_i=h(x_i,d_i)`, X, 675, 132, 13,
    { display: false, color: C.muted });
  label(s, "At inference, ATC picks the highest-scoring action.", 214, 661, 830, 25, 13, { color: C.muted });
  note(s, [
    "For each training request all six actions are generated and evaluated in both refinement states. Average the valid or failure utility over the two states.",
    "Temperature 0.25 yields a soft distribution over actions. Minimize the mean KL divergence from that target distribution to the MLP policy. The deployment policy uses argmax and invokes ChordEdit once for the requested refinement state.",
  ], ["paper", "chord"]);

  const p = newSlide(deck, l.content, l.title, "Proximal Refinement Is a Separate Factor");
  const start = node(p, 475, 151, 330, 66, "One selected transport action", "", "active");
  const latent = node(p, 475, 251, 330, 63, "Same transported latent");
  link(p, start, latent, "bottom", "top");
  const left = node(p, 110, 370, 420, 60, "Direct decoding", "Refinement off");
  const right = node(p, 700, 370, 465, 60, "Cleanup and decoding", "Refinement on", "active");
  link(p, latent, left, "bottom", "top", "elbow");
  link(p, latent, right, "bottom", "top", "elbow");
  equation(p, "Unrefined output", tex`y^{(0)}=D(z_{\mathrm{tr}})`, 110, 505, 420, 32, centered);
  equation(p, "Cleanup noising", tex`z_c=\alpha_{t_c}z_{\mathrm{tr}}+\sigma_{t_c}\epsilon,\quad t_c=0.30`,
    700, 475, 465, 24, centered);
  equation(p, "Refined output", tex`y^{(1)}=D\!\left(P_\theta(z_c,t_c,c_{\mathrm{t}})\right)`, 700, 535, 465, 28, centered);
  take(p, "The action stays fixed. Cleanup reuses the transport noise.");
  note(p, [
    "The selected action and resulting transported latent are held fixed. The off branch decodes the transported latent with the frozen VAE decoder D.",
    "The on branch reuses the transport noise to perturb the latent at the fixed cleanup timestep 0.30, then uses the target-conditioned clean prediction and the same decoder.",
  ], ["paper", "chord"]);
}

const policyNames = [["original", "Original"], ["direction_specific", "Direction-specific"], ["adaptive", "ATC"]];
const nfmt = n => n.toLocaleString("en-US");
function protocol(deck, l) {
  const s = newSlide(deck, l.content, l.title, "Four Policies Share One Test Protocol");
  const counts = [
    [data.workload.training.requests, "Training requests"],
    [data.workload.validation.requests, "Validation requests"],
    [data.automatic.methods.original[OFF].n, "Held-out test requests"],
  ];
  counts.forEach(([n, name], i) => {
    const x = X + i * 392;
    label(s, String(n), x, 148, 345, 72, 41, { bold: true, color: C.blue });
    label(s, name, x, 226, 345, 34, 19);
  });
  label(s, "CelebA [5], 8 directions across 4 attribute families, generation seed 42", X, 285, BW, 42, 19, { color: C.muted });
  line(s, "Protocol separator", X, 343, BW);
  section(s, "Four policies with refinement off and on", X, 365, 590);
  const rows = [
    ["Original ChordEdit", "Released default"],
    ["Global tuned", "Same pair and exact same outputs"],
    ["Direction-specific tuned", "One validation-tuned pair per direction"],
    ["Proposed ATC", "One image- and direction-conditioned pair"],
  ];
  rows.forEach(([name, rule], i) => {
    const y = 407 + 49 * i;
    label(s, name, X, y, 255, 37, 16, { bold: true });
    label(s, rule, 327, y, 380, 37, 15, { color: C.muted });
  });
  equation(s, "Original policy parameters", tex`(1.0,0.75)`, 489, 426, 145, 17, { display: false, color: C.muted });
  section(s, "Measures", 752, 365, 445);
  [
    "Frozen CLIP linear-head target success",
    "ArcFace cosine on valid face pairs",
    "Descriptive human judgments",
    "GPU timing and peak allocated memory",
  ].forEach((name, i) => label(s, name, 752, 407 + 49 * i, 455, 37, 16));
  note(s, [
    "The four families are hair color, expression, eyeglasses and mustache. The test split holds out 15 requests per direction for 120 total. All policies use the same frozen generator and single generation seed.",
    "Global validation tuning selected the released default. The 240 Original and Global test edits matched byte for byte across both refinement states.",
  ], ["paper", "celeba", "clip", "face", "archive", "efficiency"]);
}

const signed = (n, digits = 2) => (n < 0 ? "-" : "+") + Math.abs(n).toFixed(digits);
const fmt = n => n.toFixed(3);
function outcomeTable(s) {
  const methods = data.automatic.methods;
  const values = [
    ["Policy", "Off", "On", "Off", "On"],
    ...policyNames.map(([key, name]) => [
      name, String(methods[key][OFF].success), String(methods[key][ON].success),
      fmt(methods[key][OFF].arcface), fmt(methods[key][ON].arcface),
    ]),
  ];
  const widths = [192, 81, 81, 85, 85];
  label(s, "Success / 120", 262, 195, 162, 27, 15, { bold: true, color: C.blue, align: "center" });
  label(s, "Mean ArcFace", 424, 195, 170, 27, 15, { bold: true, color: C.blue, align: "center" });
  const table = s.tables.add({
    rows: values.length, columns: values[0].length, left: X, top: 239,
    width: 524, height: 223, columnWidths: widths, values,
  });
  table.styleOptions = { headerRow: false, firstColumn: false, bandedRows: false, bandedColumns: false };
  values.forEach((row, r) => {
    table.rows[r].height = r === 0 ? 49 : 58;
    row.forEach((_, c) => {
      const cell = table.getCell(r, c);
      cell.fill = r === 0 ? C.pale : r === 3 ? C.tint : C.white;
      cell.text.style = font(c === 0 ? 15 : 16, { align: c === 0 ? "left" : "center", bold: r === 0 || r === 3 });
      const range = table.cells.block({ row: r, column: c, rowCount: 1, columnCount: 1 });
      range.assign({ anchor: "middle", margins: { left: c === 0 ? 10 : 0, right: 0, top: 0, bottom: 0 } });
    });
  });
  table.borders.assign(border(C.line, 0.75));
}
function pairedPlot(s) {
  section(s, "ATC minus Direction-specific", 660, 155, 540);
  label(s, "Paired success difference in percentage points", 660, 191, 543, 34, 16, { color: C.muted });
  const plotLeft = 748;
  const plotWidth = 425;
  const px = n => plotLeft + (n + 6) * plotWidth / 12;
  for (const n of [-6, -4, -2, 0, 2, 4, 6]) {
    line(s, "Grid " + n, px(n), 257, n === 0 ? 2 : 1, 164, n === 0 ? C.grayBar : C.line);
    label(s, n < 0 ? "−" + Math.abs(n) : String(n), px(n) - 18, 426, 36, 31, 13, { align: "center", color: C.muted });
  }
  [OFF, ON].forEach((condition, i) => {
    const row = data.paired[condition].success_pp;
    const y = 296 + 82 * i;
    label(s, i === 0 ? "Off" : "On", 660, y - 18, 79, 35, 16, { bold: true });
    line(s, "Confidence interval", px(row.low), y, px(row.high) - px(row.low), 2.5, C.blue);
    line(s, "Confidence interval lower cap", px(row.low), y - 7, 1.5, 16, C.blue);
    line(s, "Confidence interval upper cap", px(row.high), y - 7, 1.5, 16, C.blue);
    shape(s, "Paired point estimate", px(row.mean) - 6, y - 5, 12, 12, C.blue, noLine, "ellipse");
    shape(s, "Interval annotation background", px(row.mean) - 106, y - 32, 212, 21, C.paper);
    const delta = signed(row.mean) + "\\;[" + signed(row.low) + "," + signed(row.high) + "]";
    equation(s, "Paired success interval, refinement " + (i === 0 ? "off" : "on"), delta,
      px(row.mean) - 106, y - 22, 212, 13.5, { ...centeredInline, color: C.blue });
  });
  label(s, "95% descriptive, stratified request bootstrap", 660, 472, 540, 35, 15, { color: C.muted });
}
function results(deck, l, images) {
  const s = newSlide(deck, l.content, l.title, "ATC Does Not Consistently Beat Direction-Specific Tuning");
  section(s, "Held-out automatic results", X, 155, 560);
  outcomeTable(s);
  pairedPlot(s);
  take(s, "Success differences change sign with refinement. Both intervals include zero.");
  foot(s, "ArcFace uses valid face pairs. Global exactly matches Original.");
  note(s, [
    "All success counts are out of 120. ArcFace has 120 valid pairs for each policy with refinement off, 120 for Direction-specific on, and 119 for each of Original and ATC on.",
    "The interval is a descriptive 95% stratified bootstrap over paired held-out requests within each editing direction, using " + nfmt(data.bootstrap.replicates) + " replicates. It is conditional on these requests and this protocol.",
    "ATC wins on three and loses on one request without refinement. With refinement it wins on two and loses on three. The manuscript and appendix also report paired ArcFace differences and intervals.",
  ], ["paper", "uncertainty", "face"]);

  const p = newSlide(deck, l.content, l.title, "Refinement Changes the Attribute–Identity Balance");
  section(p, "Add a mustache · Original ChordEdit", X, 153, 775);
  panels(p, "refinement", [source, ["off", "Refinement off"], ["on", "Refinement on"]], X, 208, 243, 26, images);
  label(p, "Refinement reduces severe distortions while changing facial appearance.", X, 509, 800, 46, 17,
    { wrap: "square", vertical: "top" });
  const off = data.automatic.methods.original[OFF];
  const on = data.automatic.methods.original[ON];
  const change = (before, after) => "\\mathbf{" + before + "}\\longrightarrow\\mathbf{" + after + "}";
  const h = [[change(off.success, on.success), "Successful edits out of 120"],
    [change(fmt(off.arcface), fmt(on.arcface)), "Mean ArcFace cosine"]];
  h.forEach(([value, caption], i) => {
    const top = 207 + i * 142;
    equation(p, caption + " before and after refinement", value, 898, top + 33, 312, i === 0 ? 41 : 31,
      { display: false, color: C.blue });
    label(p, caption, 898, top + 68, 305, 37, 16, { color: C.muted });
  });
  take(p, "Refinement raises target success and lowers mean ArcFace across all three policies.");
  note(p, ["Numbers on the right summarize Original across the test split. Direction-specific and ATC show the same directional changes.",
    "The matched edit still shows a mustache after cleanup; the face looks different. Read the case as an illustration, not as the basis of the aggregate.",
    caseCue("refinement")], ["paper", "archive", "face"]);

  const a = newSlide(deck, l.content, l.title, "Human Audit · Fewer Artifacts, Lower Identity Retention");
  section(a, "Original ChordEdit · counts out of 24 per condition", X, 151, 750);
  const measures = [["Severe artifacts", "severe"], ["Identity retained", "retained"], ["Target correct", "correct"]];
  const human = data.audit.methods.original;
  const axisType = { typeface: FONT, fontSize: "15pt", color: C.muted };
  const chart = a.charts.add("bar", {
    position: position(64, 195, 850, 367), categories: measures.map(([heading]) => heading),
    series: [
      { name: "Refinement off", values: measures.map(([, key]) => human[OFF][key]), fill: C.grayBar },
      { name: "Refinement on", values: measures.map(([, key]) => human[ON][key]), fill: C.blue },
    ],
    barOptions: { direction: "column", grouping: "clustered", gapWidth: 95 },
    hasLegend: true, legend: { position: "bottom", overlay: false, textStyle: axisType },
    xAxis: { textStyle: axisType, line: border(C.grayBar) },
    yAxis: { min: 0, max: 24, majorUnit: 6, numberFormatCode: "0", textStyle: axisType,
      majorGridlines: border(C.line) },
    dataLabels: { showValue: true, position: "outEnd", textStyle: { ...axisType, color: C.ink, bold: true } },
  });
  chart.titlePlacement = "none";
  label(a, String(data.audit.items), 940, 207, 260, 73, 42, { color: C.blue, bold: true });
  label(a, "outputs from 24 requests\n(6 outputs per request)", 940, 282, 270, 74, 18,
    { wrap: "square", vertical: "top" });
  label(a, "Two initial raters.\nA third adjudicated disagreements.", 940, 382, 275, 112, 17,
    { wrap: "square", vertical: "top", color: C.muted });
  take(a, "Blinding could not be verified. Treat these judgments as descriptive.");
  foot(a, "Direction-specific and ATC show comparable changes after refinement.");
  note(a, [
    "The same 24 held-out requests were scored for all three distinct policies, with both refinement conditions. Two separately randomized initial rater packets were followed by adjudication of disagreements.",
    "The records establish that the packets concealed labels. They cannot establish maintained blinding or independence. These figures summarize the recorded judgments, with no inferential claim.",
  ], ["paper", "audit"]);
}

function qualitative(deck, l, images) {
  const s = newSlide(deck, l.content, l.title, "ATC Helps on Some Requests and Lags on Others");
  section(s, "Held-out cases · refinement off · seed 42", X, 139, 620);
  panels(s, "mustache", defaultPanels, X, 181, 168, 25, images);
  panels(s, "smile", defaultPanels, X, 409, 168, 25, images);
  section(s, "Mustache addition", 680, 189, 505);
  label(s, "ATC adds a more visible mustache. Its output is byte-identical to Original.", 680, 224, 509, 105, 21,
    { wrap: "square", vertical: "top" });
  line(s, "Case separator", X, 388, BW);
  section(s, "Smile addition", 680, 418, 505);
  label(s, "Direction-specific makes a broader smile. Human raters accepted both smiles.", 680, 453, 509, 113, 21,
    { wrap: "square", vertical: "top" });
  line(s, "Conclusion separator", X, 625, BW);
  label(s, "Individual cases illustrate policy behavior. Aggregate evidence is on slide 10.", X, 637, BW - 60, 39, 17,
    { color: C.blue, bold: true });
  note(s, [
    "Mustache case: ATC and Original outputs match byte for byte. The held-out case was selected for a visual contrast with Direction-specific tuning.",
    caseCue("mustache"),
    "Smile case: only Direction-specific passed the automatic classifier, but both smiles were accepted in the descriptive human audit. Blinding could not be verified.",
    caseCue("smile"),
  ], ["paper", "archive", "audit"]);

  const g = newSlide(deck, l.content, l.title, "A High Identity Score Can Mask Editing Failure");
  section(g, "Remove eyeglasses · refinement off", X, 151, 808);
  panels(g, "glasses", defaultPanels, X, 203, 231, 25, images);
  label(g, "Glasses remain visible in both outputs.", X, 491, 790, 44, 19);
  const directionCases = data.glassesDirection;
  const mean = fmt(directionCases.direction_specific[OFF].arcface);
  const unrefined = directionCases.direction_specific[OFF];
  equation(g, "Eyeglasses removal success count",
    "\\mathbf{" + unrefined.success + "\\,/\\," + unrefined.n + "}",
    880, 238, 320, 43, { display: false, color: C.blue });
  label(g, "Automatic successes for every\npolicy, with refinement off or on", 880, 282, 320, 71, 16,
    { wrap: "square", vertical: "top" });
  equation(g, "Eyeglasses removal mean ArcFace", "\\mathbf{" + mean + "}",
    880, 399, 320, 40, { display: false, color: C.blue });
  label(g, "Mean ArcFace for\nDirection-specific, refinement off", 880, 438, 327, 66, 16,
    { wrap: "square", vertical: "top" });
  take(g, "The result applies to the selected test-time policies.", 573);
  foot(g, "The six actions were not exhaustively evaluated on every test request.");
  note(g, [
    "Every selected test-time policy had zero automatic eyeglasses-removal successes in both refinement conditions.",
    "0.930 is a direction-level mean. The displayed Direction-specific and ATC outputs happen to be byte-identical, both with ArcFace 0.964. Neither removed the visible glasses.",
    "Other actions were not exhaustively evaluated for every test request. The result does not establish that every action fails.",
    caseCue("glasses"),
  ], ["paper", "archive", "uncertainty", "face"]);
}

function efficiency(deck, l) {
  const s = newSlide(deck, l.content, l.title, "ATC Adds Little Online Time and Needs Offline Work");
  const eff = data.efficiency.methods;
  const a = eff.adaptive;
  const online = a.feature_sec + a.mlp_sec;
  const mem = a.peak_gib - eff.original.peak_gib;
  section(s, "Online cost on a Tesla T4 in FP32", X, 151, 800);
  const metric = (value, unit) => "\\mathbf{" + value + "}\\,\\mathrm{" + unit + "}";
  const metrics = [
    [metric((1000 * online).toFixed(2), "ms"), "Total controller time per request"],
    [metric("+" + mem.toFixed(3), "GiB"), "Peak allocated GPU memory"],
    [metric(a.pipeline_s[OFF].toFixed(2) + "\\,/\\," + a.pipeline_s[ON].toFixed(2), "s"),
      "Pipeline time, refinement off and on"],
  ];
  metrics.forEach(([value, description], i) => {
    const x = X + 389 * i;
    equation(s, description, value, x, 222, 379, i === 2 ? 34 : 41, { display: false, color: C.blue });
    label(s, description, x, 265, 368, 48, 16, { color: C.muted, wrap: "square", vertical: "top" });
  });
  section(s, "Controller breakdown", X, 331, 255);
  equation(s, "Frozen CLIP time", metric((1000 * a.feature_sec).toFixed(2), "ms"), 325, 344, 108, 18, { display: false });
  label(s, "Frozen CLIP features", 440, 323, 255, 43, 17);
  equation(s, "MLP and selection time", metric((1000 * a.mlp_sec).toFixed(2), "ms"), 727, 344, 97, 18, { display: false });
  label(s, "MLP and action selection", 832, 323, 360, 43, 17);
  line(s, "Cost separator", X, 395, BW);
  section(s, "Offline generation and scoring", X, 426, 800);
  [['training', "training outputs"], ['validation', "shared validation outputs"]].forEach(([key, name], i) => {
    const x = X + 496 * i;
    label(s, nfmt(data.workload[key].generated), x, 461, 470, 66, 32, { bold: true, color: C.blue });
    label(s, name, x, 531, 470, 37, 18);
  });
  foot(s, "Fixed-policy tuning shares the validation grid. Feature caching and MLP fitting add work.");
  note(s, [
    "GPU measurements used a single Tesla T4 in FP32, common warm-up and CUDA synchronization. The pipeline excludes source I/O, scoring and saving. These timings are ChordEdit pipeline calls, with controller time measured separately once per request.",
    "Component timings are rounded independently. Additional memory is the difference in peak allocated PyTorch GPU memory between ATC and Original.",
    "Both offline grids were generated and scored. The validation grid is reused for fixed-policy tuning and controller model selection. Feature caching and MLP fitting add offline work without verified standalone wall-time estimates.",
  ], ["paper", "efficiency"]);
}

function closing(deck, l) {
  const e = newSlide(deck, l.content, l.title, "What Does the Source Image Add?");
  const claims = [
    ["What we observed", "ATC sometimes selects different actions for images within the same edit direction."],
    ["Open comparison", "A learned direction-only controller would help isolate the value of the image features."],
    ["Evidence limits", "120 test requests, one generation seed, imperfect automatic proxies, and unverified audit blinding."],
  ];
  claims.forEach(([heading, body], i) => {
    const y = 160 + i * 107;
    section(e, heading, X, y, 240);
    label(e, body, 320, y - 2, 875, 70, 21, { wrap: "square", vertical: "top" });
    if (i < claims.length - 1) line(e, heading + " separator", X, y + 79, BW);
  });
  shape(e, "Research question background", X, 527, BW, 103, C.tint);
  label(e, "When does image-specific information add value\nbeyond direction-specific parameter selection?",
    X + 20, 538, BW - 40, 80, 23, { bold: true, color: C.navy, align: "center", wrap: "square" });
  foot(e, "Related work revisits the ChordEdit backbone [2].");
  note(e, [
    "The action counts confirm nonconstant choices. Without a learned direction-only control, this experiment cannot isolate the contribution of image information from other differences in the decision rule.",
    "Li et al. give a follow-up analysis of the ChordEdit backbone. The open comparison here is specific to the proposed controller.",
  ], ["paper", "followup", "uncertainty", "audit"]);

  const c = newSlide(deck, l.content, l.title, "Conclusion");
  const conclusions = [
    ["Contribution", "Adaptive Transport Control learns to select ChordEdit transport parameters from the source image and edit direction while keeping the generator frozen."],
    ["Main result", "ATC selects actions with low online overhead and shows no consistent improvement over validation-tuned direction‑specific control."],
    ["Refinement trade-off", "Proximal refinement substantially changes the balance among attribute correctness, identity preservation, and visual quality."],
  ];
  conclusions.forEach(([heading, body], i) => {
    const y = 153 + 154 * i;
    if (i) line(c, "Conclusion separator " + i, X, y - 16, BW);
    line(c, heading + " accent", X, y + 5, 4, 103, C.accent);
    label(c, heading, X + 23, y, 340, 40, 20, { bold: true, color: C.navy });
    label(c, body, 431, y + 7, 763, 102, 22, { wrap: "square", vertical: "top" });
  });
  note(c, [
    "The contribution is the conditional parameter-selection method. The results do not show consistent superiority over the tuned direction-specific comparison.",
    "Remind the audience to interpret automatic and human evidence in light of the caveats on the preceding slides.",
  ], ["paper", "uncertainty", "audit", "efficiency"]);

  const b = newSlide(deck, l.content, l.title, "References");
  line(b, "Bibliography column divider", 635, 144, 1, 495, C.line);
  references.forEach(([, number, authors, title, venue], i) => {
    const x = i < 3 ? X : 669;
    const y = 155 + 165 * (i % 3);
    label(b, number, x, y, 42, 31, 16, { bold: true, color: C.blue });
    label(b, authors, x + 49, y, 478, 31, 16, { color: C.muted });
    label(b, title, x + 49, y + 36, 480, 78, 17, { bold: true, color: C.navy, wrap: "square", vertical: "top" });
    label(b, venue, x + 49, y + 121, 480, 29, 15, { italic: true, color: C.muted });
    if (i % 3 !== 2) line(b, number + " bibliography separator", x + 49, y + 153, 480);
  });
  note(b, [], references.map(([key]) => key));

  const t = newSlide(deck, l.closing, l.closeTitle, "Thank You");
  label(t, "Questions & Discussion", X, 319, BW, 61, 25, { color: C.ice, align: "center" });
  line(t, "Closing accent", (W - 88) / 2, 414, 88, 4, C.accent);
  label(t, researchTitle, X, 459, BW, 96, 23, { color: C.white, align: "center", wrap: "square" });
  note(t, ["Invite questions and discussion."], ["paper"]);
}

function hashBytes(bytes) {
  return createHash("sha256").update(bytes).digest("hex");
}

async function loadImages() {
  const images = new Map();
  const evidence = JSON.parse(await fs.readFile(path.join(build, "private-assets.json"), "utf8"));
  for (const [key, c] of Object.entries(data.cases)) {
    if (evidence[key]?.sample_id !== c.sample_id) throw new Error("Mismatched image provenance for " + key);
    const variants = [...Object.keys(c.variants), ...(key === "timestep" ? [] : ["source"])];
    for (const variant of variants) {
      const name = key + "-" + variant;
      const png = await fs.readFile(path.join(build, "private-images", name + ".png"));
      const expected = variant === "source" ? evidence[key].source.png_sha256 : evidence[key].edits[variant].sha256;
      if (hashBytes(png) !== expected) throw new Error("Image differs from the verified PNG: " + name);
      images.set(name, png);
    }
  }
  return images;
}

async function completePackage(pkg) {
  const parts = Object.keys(pkg.files).filter(name => /^ppt\/.*charts\/embeddings\/[^/]+\.xlsx$/u.test(name));
  if (parts.length !== 1) throw new Error("Expected one embedded chart workbook.");
  const workbook = await JSZip.loadAsync(await pkg.file(parts[0]).async("nodebuffer"));
  const stylesPath = "xl/styles.xml";
  const styles = await workbook.file(stylesPath).async("string");
  // The exporter writes an empty default font record for this new chart.
  const patched = styles.replace(/<x:font\s*\/>/u, '<x:font><x:sz val="11"/><x:name val="Arial"/></x:font>');
  if (patched === styles && !styles.includes('val="Arial"')) throw new Error("Unexpected chart workbook font record.");
  workbook.file(stylesPath, patched);
  const worksheet = "xl/worksheets/sheet1.xml";
  const sheetXml = await workbook.file(worksheet).async("string");
  workbook.file(worksheet, sheetXml.replace("</x:sheetData>",
    '<x:row r="7"><x:c r="A7" t="inlineStr"><x:is><x:t>Source: reports/paper/human_audit_aggregates.json, methods.original</x:t></x:is></x:c></x:row></x:sheetData>'));
  pkg.file(parts[0], await workbook.generateAsync({ type: "nodebuffer", compression: "DEFLATE" }));
  console.log("Embedded equation SVGs with compatibility images: " + await addEquationFallbacks(pkg, sharp));
}

async function main() {
  if (process.argv.length !== 2) throw new Error("Usage: node presentation/generate_slides.mjs");
  const images = await loadImages();
  const deck = Presentation.create({ slideSize: { width: W, height: H } });
  const layout = titleLayouts(deck);
  introduction(deck, layout, images);
  chordedit(deck, layout, images);
  controller(deck, layout);
  supervision(deck, layout);
  protocol(deck, layout);
  results(deck, layout, images);
  qualitative(deck, layout, images);
  efficiency(deck, layout);
  closing(deck, layout);
  const name = "slides";
  const candidatePath = path.join(build, name + "-draft.pptx");
  const finalDir = await fs.mkdtemp(path.join(build, "validated-" + name + "-"));
  const finalPath = path.join(finalDir, name + ".pptx");
  await (await PresentationFile.exportPptx(deck)).save(candidatePath);
  const pkg = await JSZip.loadAsync(await fs.readFile(candidatePath));
  await completePackage(pkg);
  await fs.writeFile(candidatePath, await pkg.generateAsync({ type: "nodebuffer", compression: "DEFLATE" }));
  const requirements = {
    workspaceDir: root, candidatePath, finalPath, pythonExecutable: python,
    integrityValidatorPath: path.join(container, "inspect_presentation_package_integrity.py"),
    layoutValidatorPath: path.join(container, "inspect_presentation_layout_geometry.py"),
    layoutArgs: ["--expected-slide-size-emu", "12192000,6858000", "--validate-bullet-geometry",
      "--require-native-table-slide", "10"],
    explicitTotalSlideCount: 19, requiredNativeTableOwnerSlides: [10], requiredNativeChartOwnerSlides: [12],
    requiredEmbeddedWorkbookChartOwnerSlides: [12],
    fontPolicy: { basis: "design", families: [FONT] }, verifyArtifactToolImport: true,
    receiptPath: path.join(build, name + "-validation.json"),
  };
  let validated = finalPath;
  try {
    await finalizePresentation(requirements);
  } catch (error) {
    // The Windows sandbox can deny hard links. This specific call occurs
    // after package, chart, layout, import and candidate-hash validation.
    if (error.code !== "EPERM" || error.syscall !== "link" || error.dest !== finalPath ||
        path.dirname(error.path) !== finalDir || !error.path.endsWith(".validated")) throw error;
    validated = candidatePath;
    console.log("Package checks passed. Publishing by copy because hard links are unavailable.");
  }
  const outputPath = path.join(here, name + ".pptx");
  await fs.copyFile(validated, outputPath);
  const hash = async filename => hashBytes(await fs.readFile(filename));
  if (await hash(validated) !== await hash(outputPath)) throw new Error("Published deck differs from the validated bytes.");
  console.log(outputPath);
}

await main();
