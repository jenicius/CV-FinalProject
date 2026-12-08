import fs from "node:fs/promises";
import path from "node:path";
import { createHash } from "node:crypto";
import { createRequire } from "node:module";
import { fileURLToPath, pathToFileURL } from "node:url";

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
  white: "#FFFFFF", ink: "#192534", muted: "#4B5D70", blue: "#255786",
  tint: "#EAF2F9", pale: "#F2F5F8", line: "#D5DEE7", grayBar: "#8595A6",
};
const FONT = "Arial";
const MATH = FONT;
const OFF = "no_refinement";
const ON = "refinement";
const sources = {
  paper: "[1] Tang, Vo, and Le, project manuscript, reports/paper/main.tex.",
  chord: "[2] Lu et al., ChordEdit, project bibliography; https://arxiv.org/abs/2602.19083.",
  clip: "[3] Radford et al., Learning Transferable Visual Models from Natural Language Supervision; https://proceedings.mlr.press/v139/radford21a.html.",
  face: "[4] Deng et al., ArcFace; https://openaccess.thecvf.com/content_CVPR_2019/html/Deng_ArcFace_Additive_Angular_Margin_Loss_for_Deep_Face_Recognition_CVPR_2019_paper.html.",
  celeba: "[5] Liu et al., CelebA; https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html.",
  archive: "[6] reports/paper/qualitative_selection.md; docs/chordedit_recovery_checksums.json; manifests/test.jsonl.",
  uncertainty: "[7] reports/paper/appendices/generated_tables.tex; scripts/build_paper_appendix.py.",
  audit: "[8] reports/paper/human_audit_aggregates.json; docs/blinded_audit.md.",
  efficiency: "[9] reports/efficiency/efficiency_*.json; reports/paper/offline_workload.json.",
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
  if (caption) label(s, caption, x + 4, y + h / 2, w - 8, h / 2 - 4, 14, { align: "center", color: C.muted });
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
    if (images.has(id)) {
      const bytes = images.get(id);
      s.images.add({ name: id, alt: caption + " for " + data.cases[key].sample_id,
        blob: bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength),
        contentType: "image/png", fit: "contain", position: position(left, y, side, side) });
    } else {
      shape(s, id + " private portrait placeholder", left, y, side, side, C.pale, border());
      label(s, "Portrait withheld", left + 3, y + side / 2 - 17, side - 6, 34, side < 125 ? 10.5 : 13,
        { align: "center", color: C.muted });
    }
    label(s, caption, left - 5, y + side + 4, side + 10, 30, side < 135 ? 12 : 14, { align: "center", bold: true });
  });
}
const source = ["source", "Source"];
const defaultPanels = [source, ["direction", "Direction-specific"], ["atc", "ATC"]];

// Math is authored as editable vector text and fraction rules. The small layout
// tree makes the distinction between an operator, a script, and a fraction explicit.
const roman = value => ({ value, upright: true });
const script = (base, sub, sup) => ({ base, sub, sup });
const frac = (numerator, denominator) => ({ numerator, denominator });
const eq = (...parts) => parts;
const op = value => roman(" " + value + " ");
const sub = (base, index) => script(base, index);
const sup = (base, index) => script(base, null, index);
const halfPt = size => Math.round(size * 2) / 2;
function mathWidth(value, size, italic) {
  canvas.font = (italic ? "italic " : "") + (size * 4 / 3) + "px " + JSON.stringify(MATH);
  return canvas.measureText(value).width;
}
function mathBox(part, rawSize) {
  const size = halfPt(rawSize);
  const px = size * 4 / 3;
  if (Array.isArray(part)) {
    const parts = part.filter(item => item !== null).map(item => mathBox(item, size));
    let x = 0;
    const marks = parts.flatMap(p => {
      const result = p.marks.map(mark => ({ ...mark, x: mark.x + x }));
      x += p.width;
      return result;
    });
    return { width: x, marks };
  }
  if (part.numerator) {
    const above = mathBox(part.numerator, size * 0.92);
    const below = mathBox(part.denominator, size * 0.92);
    const width = Math.max(above.width, below.width) + 11;
    const center = (box, y) => box.marks.map(mark => ({ ...mark, x: mark.x + (width - box.width) / 2, y: mark.y + y }));
    return { width, marks: [
      ...center(above, -px * 0.59), { rule: true, x: 0, y: 0, width }, ...center(below, px * 0.59),
    ] };
  }
  if (part.base) {
    const base = mathBox(part.base, size);
    const above = part.sup ? mathBox(part.sup, size * 0.66) : { width: 0, marks: [] };
    const below = part.sub ? mathBox(part.sub, size * 0.66) : { width: 0, marks: [] };
    const attach = (box, y) => box.marks.map(mark => ({ ...mark, x: mark.x + base.width, y: mark.y + y }));
    return { width: base.width + Math.max(above.width, below.width) + 0.8, marks: [
      ...base.marks, ...attach(above, -px * 0.34), ...attach(below, px * 0.32),
    ] };
  }
  const value = typeof part === "string" ? part : part.value;
  const italic = typeof part === "string" && /[A-Za-zα-ω]/u.test(value);
  const padLeft = value.match(/^ +/)?.[0].length ?? 0;
  const padRight = value.match(/ +$/)?.[0].length ?? 0;
  const visible = value.trim();
  const dx = padLeft * px * 0.24;
  const width = dx + mathWidth(visible, size, italic) + padRight * px * 0.24;
  return { width, marks: visible ? [{ value: visible, italic, size, x: dx, y: 0, px, width: width - dx }] : [] };
}
function equation(s, name, expression, x, mid, w, size = 25, align = "left") {
  const box = mathBox(expression, size);
  if (box.width > w + 1) throw new Error(name + " exceeds its equation frame (" + box.width + " > " + w + ")");
  const left = x + (align === "center" ? (w - box.width) / 2 : 0);
  box.marks.forEach((m, index) => {
    if (m.rule) {
      line(s, name + " fraction rule " + index, left + m.x, mid + m.y, m.width, 1.45, C.ink);
    } else {
      label(s, m.value, left + m.x, mid + m.y - m.px * 0.72, m.width + 9, m.px * 1.44, m.size,
        { name: name + " / " + (index + 1) + " " + m.value, face: MATH, italic: m.italic });
    }
  });
}
const z0 = sub("z", "0");
const zt = sub("z", "t");
const ztr = sub("z", roman("tr"));
const zc = sub("z", "c");
const cs = sub("c", "s");
const ct = sub("c", "t");
const tc = sub("t", "c");
const P = sub("P", "θ");
const R = sub("R", "θ");
const uhat = sub("u\u0302", "θ");
const sigma = t => sub("σ", t);
const alpha = t => sub("α", t);
const utility = (letter, condition) => script(letter, "i", eq("(", condition, ")"));
const action = eq("(", "a", ")");
const ubar = sub("U\u0304", "i");
const calA = roman("𝒜");
const calL = roman("ℒ");
const pi = sub("π", "ψ");
const prob = script("p", "i", roman("∗"));
const y = condition => sup("y", eq("(", condition, ")"));
const arg = eq(sub(roman("arg max"), eq("a", op("∈"), calA)));

function titleLayouts(deck) {
  const master = deck.masters.add("ChordEdit");
  const cover = deck.layouts.add("Research cover");
  const content = deck.layouts.add("Research content");
  for (const layout of [cover, content]) layout.setParentLayoutId(master.id);
  const coverTitle = defineLayoutSlot(cover, {
    name: "Title", type: "title", index: 0, position: position(X, 161, 1125, 226),
    style: font(45, { bold: true, vertical: "top", wrap: "square" }),
  });
  const title = defineLayoutSlot(content, {
    name: "Title", type: "title", index: 0, position: position(X, 54, BW, 62),
    style: font(32, { bold: true }),
  });
  addSlideNumber(content, { position: position(1176, 659, 34, 26), style: font(12, { align: "right", color: C.muted }) });
  return { cover, coverTitle, content, title };
}
function newSlide(deck, layout, slot, value) {
  const s = deck.slides.add({ layoutId: layout.id, background: { fill: C.white } });
  const title = fillLayoutSlot(s, slot, value);
  if (layout.name === "Research content") {
    canvas.font = 'bold 42.6667px Arial';
    const width = canvas.measureText(value).width;
    if (width > 1100) title.text.style = font(Math.max(28, Math.floor((32 * 1100 / width) * 2) / 2), { bold: true });
  }
  return s;
}

function introduction(deck, layout, images) {
  const s = newSlide(deck, layout.cover, layout.coverTitle,
    "Adaptive Transport Control for\nFacial Attribute Editing with ChordEdit");
  line(s, "Cover rule", X, 414, 72, 4, C.blue);
  label(s, "Tang Xuan Bac · Vo Gia Huy · Le Dai King", X, 439, BW, 42, 22, { bold: true });
  label(s, "University of Science, Vietnam National University Ho Chi Minh City", X, 487, BW, 37, 20, { color: C.muted });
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
  equation(s, "Noisy latent", eq(z0, op("="), "E(x),", roman("   "), zt, op("="), alpha("t"), z0,
    op("+"), sigma("t"), "ε,", roman("   "), "ε", op("∼"), "𝒩", roman("(0,"), "I", roman(")")), X, 477, 554, 22);
  section(s, "One clean-latent estimate per prompt", 655, 411, 555);
  equation(s, "Clean prediction", eq(P, "(", zt, ", t, c)", op("="),
    frac(eq(zt, op("−"), sigma("t"), sub("ε\u0302", "θ"), "(", zt, ", t, c)"), alpha("t"))), 655, 477, 550, 24);
  line(s, "Residual separator", X, 543, BW);
  equation(s, "Residual", eq(R, "(", z0, ", t)", op("="), P, "(", zt, ", t, ", ct, ")",
    op("−"), P, "(", zt, ", t, ", cs, ")"), X, 597, BW, 30, "center");
  foot(s, "The frozen predictor sees the same noisy latent under both prompts.");
  note(s, ["E is the frozen VAE encoder. Pθ is a clean-latent estimate formed with the pretrained noise predictor.",
    "Use the same normalized timestep and noise realization under both prompts. The subtraction is target minus source."], ["paper", "chord"]);

  const p = newSlide(deck, l.content, l.title, "Two Parameters Control ChordEdit’s Edit");
  section(p, "Stabilized transport field", X, 146, 620);
  equation(p, "Stabilized field", eq(uhat, "(", z0, "; τ, δ)", op("="),
    frac(eq("(τ + δ)", R, "(", z0, ", τ)", op("+"), "δ", R, "(", z0, ", τ + δ)"), "τ + 2δ")),
    X, 224, 652, 24);
  section(p, "Transport update", X, 305, 620);
  equation(p, "Transport update", eq(ztr, op("="), z0, op("+"), "λ", uhat, "(", z0, "; τ, δ)"),
    X, 369, 650, 29);
  const start = node(p, X, 426, 164, 55, "Encoded latent");
  const end = node(p, 511, 426, 186, 55, "Transported latent", "", "active");
  link(p, start, end);
  label(p, "λ scales the step · τ sets the time", 237, 398, 271, 30, 12.5, { align: "center", color: C.muted });
  label(p, "Fixed offset δ = 0.15 · Original default (λ, τ) = (1.0, 0.75)", X, 514, 670, 37, 16);
  section(p, "A matched mustache edit", 760, 146, 442);
  panels(p, "timestep", [["early", "τ = 0.65"], ["late", "τ = 0.75"]], 760, 196, 208, 26, images);
  label(p, "Same λ = 1.0 and refinement on.\nThe classifier accepts only τ = 0.75.", 760, 452, 440, 83, 17,
    { wrap: "square", vertical: "top" });
  take(p, "ATC learns which pair to use for a given portrait and direction.");
  note(p, [
    "The two residual evaluations are at τ and τ + δ. The released default uses λ = 1.0, τ = 0.75 and δ = 0.15.",
    "The matched comparison fixes λ, the refinement state, seed and prompts. A distinct mustache is visible in the later-timestep result.",
    caseCue("timestep"),
  ], ["paper", "chord", "archive"]);
}

function controller(deck, l) {
  const s = newSlide(deck, l.content, l.title, "Our Method · Adaptive Transport Control");
  const input1 = node(s, X, 157, 138, 60, "Portrait");
  const input2 = node(s, X, 250, 138, 60, "Edit direction");
  const clip = node(s, 245, 150, 196, 74, "CLIP ViT-B/32", "Frozen · 512-D", "frozen");
  const hot = node(s, 245, 243, 196, 74, "One-hot encoding", "8-D direction");
  const concat = node(s, 477, 195, 146, 77, "Concatenate", "520-D input");
  const mlp = node(s, 658, 195, 157, 77, "Trainable MLP", "128 → 128 → 6", "active");
  const choose = node(s, 850, 195, 154, 77, "Argmax", "Six logits → (λ, τ)");
  const edit = node(s, 1039, 195, 171, 77, "ChordEdit", "Frozen generator", "frozen");
  link(s, input1, clip); link(s, input2, hot);
  link(s, clip, concat, "right", "left", "elbow");
  link(s, hot, concat, "right", "left", "elbow");
  link(s, concat, mlp); link(s, mlp, choose); link(s, choose, edit);
  section(s, "Image and direction features", X, 360, 535);
  equation(s, "Controller input", eq("h(x, d)", op("="), roman("["), frac(eq(sub("f", "I"), "(x)"),
    eq("‖", sub("f", "I"), "(x)", sub(roman("‖"), "2"))), roman(" ; "), sub("e", "d"),
    roman("]"), op("∈"), sup(roman("ℝ"), "520")), X, 433, 550, 23);
  section(s, "Learned action policy", 650, 360, 550);
  equation(s, "Selected action", eq(sup("a", roman("∗")), "(x, d)", op("="), arg, roman(" "), pi,
    "(a", op("∣"), "h(x, d))"),
    650, 433, 550, 24);
  section(s, "Six candidate actions", X, 523);
  equation(s, "Action grid", eq(calA, op("="), roman("{0.5, 0.7, 1.0}"), op("×"), roman("{0.65, 0.75}"),
    roman(",   |"), calA, roman("| = 6")), 345, 539, 860, 25);
  take(s, "Inference selects one action and runs the frozen editor once.");
  note(s, [
    "The projected CLIP ViT-B/32 image embedding is L2 normalized and concatenated with an eight-dimensional one-hot edit direction.",
    "Only the MLP trains. It has two 128-unit hidden layers with ReLU and dropout during training, then six logits. There is no inference-time action search or generator fine-tuning.",
  ], ["paper", "clip", "chord"]);

  const v = newSlide(deck, l.content, l.title, "Every Candidate Receives an Automatic Utility");
  section(v, "Target success", X, 175, 340);
  equation(v, "Target-success indicator", eq(utility("A", "r"), action, op("="), roman("𝟙"),
    roman("[threshold met]")), X, 238, 363, 22);
  label(v, "Frozen attribute classifier", X, 288, 351, 26, 15, { color: C.muted });
  section(v, "Signed confidence margin", 465, 175, 348);
  equation(v, "Margin range", eq(utility("m", "r"), action, op("∈"), roman("[−1, 1]")), 465, 238, 348, 24);
  label(v, "Threshold-normalized and clipped", 465, 288, 348, 26, 15, { color: C.muted });
  section(v, "Identity similarity", 855, 175, 354);
  equation(v, "ArcFace similarity", eq(utility("s", "r"), action, op("="), "ϕ(", sub("x", "i"), ")",
    sup(roman(""), roman("⊤")), "ϕ(", utility("y", "r"), action, ")"), 855, 238, 353, 23);
  label(v, "Frozen ArcFace · cosine on valid faces", 855, 288, 354, 26, 15, { color: C.muted });
  shape(v, "Utility equation background", X, 352, BW, 142, C.tint);
  section(v, "Valid-face utility", X + 25, 369, 310);
  equation(v, "Candidate utility", eq(utility("U", "r"), action, op("="), utility("A", "r"), action,
    op("+"), roman("0.25 "), utility("m", "r"), action, op("+"), roman("0.5 clip("),
    utility("s", "r"), action, roman(", 0, 1)")), X + 25, 438, BW - 50, 30, "center");
  label(v, "Unusable face pair  −1     ·     Generation failure  −2", X, 524, BW, 46, 18, { color: C.muted });
  take(v, "The utility is an automatic proxy for candidate quality.");
  foot(v, "i = request · a = action · r = refinement state (off or on)");
  note(v, [
    "For attribute presence, classifier probability at or above the frozen threshold succeeds. For absence, the probability must be strictly below the threshold.",
    "The margin changes sign across the target threshold. It divides the desired-side difference by 1 − threshold for presence or by threshold for absence, then clips to [−1, 1].",
    "ArcFace uses normalized embeddings. No valid cosine is assigned to an unusable pair or a failed generation. The utility has no validation as a model of human preference.",
  ], ["paper", "clip", "face"]);
}

function supervision(deck, l) {
  const s = newSlide(deck, l.content, l.title, "Soft Action Targets Supervise the Controller");
  const stages = [
    ["Generate edits", "6 actions × 2 states", "plain"],
    ["Score each edit", "Frozen evaluators", "frozen"],
    ["Average utility", "Across both states", "plain"],
    ["Apply softmax", "Temperature 0.25", "plain"],
    ["Fit the MLP", "KL matching", "active"],
  ].map(([heading, detail, treatment], i) => node(s, X + 234 * i, 154, 204, 77, heading, detail, treatment));
  stages.slice(1).forEach((stage, i) => link(s, stages[i], stage));
  section(s, "Utility averaged over refinement states", X, 284, 495);
  equation(s, "Average utility", eq(ubar, action, op("="),
    frac(eq(utility("U", "0"), action, op("+"), utility("U", "1"), action), roman("2"))),
    X, 359, 476, 25);
  section(s, "Soft target for each action", 590, 284, 608);
  equation(s, "Soft target", eq(prob, action, op("="), frac(
    eq(roman("exp("), ubar, action, roman("/"), "T", ")"),
    eq(sub(roman("∑"), eq("b", op("∈"), calA)), roman(" exp("), ubar, "(b)", roman("/"), "T", ")")),
    roman(",   "), "T", op("="), roman("0.25")), 590, 359, 615, 25);
  line(s, "Objective separator", X, 443, BW);
  section(s, "Minimize over controller weights ψ", X, 469, 650);
  equation(s, "KL objective", eq(calL, "(ψ)", op("="), frac(roman("1"), "N"),
    roman(" "), script(roman("∑"), "i = 1", "N"), roman(" "), sub("D", roman("KL")),
    "(", prob, roman(" ‖ "), pi, roman("(· ∣ "), sub("h", "i"), roman("))")),
    X, 550, BW, 30, "center");
  foot(s, "hᵢ = h(xᵢ, dᵢ) · At inference, ATC picks the highest-scoring action.");
  note(s, [
    "For each training request all six actions are generated and evaluated in both refinement states. Average the valid or failure utility over the two states.",
    "Temperature 0.25 yields a soft distribution over actions. Minimize the mean KL divergence from that target distribution to the MLP policy. The deployment policy uses argmax and invokes ChordEdit once for the requested refinement state.",
  ], ["paper", "chord"]);

  const p = newSlide(deck, l.content, l.title, "Proximal Refinement Is a Separate Factor");
  const start = node(p, 475, 151, 330, 66, "One selected transport action", "", "active");
  const latent = node(p, 475, 251, 330, 63, "Same transported latent");
  link(p, start, latent, "bottom", "top");
  const left = node(p, 110, 370, 420, 60, "Refinement off · decode");
  const right = node(p, 700, 370, 465, 60, "Refinement on · clean up and decode", "", "active");
  link(p, latent, left, "bottom", "top", "elbow");
  link(p, latent, right, "bottom", "top", "elbow");
  equation(p, "Unrefined output", eq(y("0"), op("="), "D(", ztr, ")"),
    110, 492, 420, 30, "center");
  equation(p, "Cleanup noising", eq(zc, op("="), alpha(tc), ztr, op("+"), sigma(tc), "ε",
    roman(",    "), tc, op("="), roman("0.30")), 700, 477, 465, 24, "center");
  equation(p, "Refined output", eq(y("1"), op("="), "D(", P, "(", zc, ", ", tc, ", ", ct, "))"),
    700, 532, 465, 26, "center");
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
  label(s, "CelebA · 8 directions across 4 attribute families · generation seed 42", X, 285, BW, 42, 19, { color: C.muted });
  line(s, "Protocol separator", X, 343, BW);
  section(s, "Matched policies × refinement off and on", X, 365, 590);
  const rows = [
    ["Original ChordEdit", "Released default  (1.0, 0.75)"],
    ["Global tuned", "Same pair and exact same outputs"],
    ["Direction-specific tuned", "One validation-tuned pair per direction"],
    ["Proposed ATC", "One image- and direction-conditioned pair"],
  ];
  rows.forEach(([name, rule], i) => {
    const y = 407 + 49 * i;
    label(s, name, X, y, 255, 37, 16, { bold: true });
    label(s, rule, 327, y, 380, 37, 15, { color: C.muted });
  });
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

const signed = (n, digits = 2) => (n < 0 ? "−" : "+") + Math.abs(n).toFixed(digits);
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
    shape(s, "Interval annotation background", px(row.mean) - 106, y - 32, 212, 21, C.white);
    label(s, signed(row.mean) + " [" + signed(row.low) + ", " + signed(row.high) + "]",
      px(row.mean) - 106, y - 34, 212, 24, 13, { align: "center", color: C.blue });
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
  const h = [[off.success + " → " + on.success, "Automatic successes / 120"],
    [fmt(off.arcface) + " → " + fmt(on.arcface), "Mean ArcFace cosine"]];
  h.forEach(([value, caption], i) => {
    const top = 207 + i * 142;
    label(p, value, 898, top, 303, 67, i === 0 ? 41 : 31, { bold: true, color: C.blue });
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
  label(g, directionCases.direction_specific[OFF].success + " / " + directionCases.direction_specific[OFF].n,
    880, 201, 320, 74, 43, { bold: true, color: C.blue });
  label(g, "Automatic successes for every\npolicy, with refinement off or on", 880, 282, 320, 71, 16,
    { wrap: "square", vertical: "top" });
  label(g, mean, 880, 365, 320, 68, 40, { bold: true, color: C.blue });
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

function end(deck, l) {
  const s = newSlide(deck, l.content, l.title, "ATC Adds Little Online Time and Needs Offline Work");
  const eff = data.efficiency.methods;
  const a = eff.adaptive;
  const online = a.feature_sec + a.mlp_sec;
  const mem = a.peak_gib - eff.original.peak_gib;
  section(s, "Online · Tesla T4, FP32", X, 151, 800);
  const metrics = [
    [(1000 * online).toFixed(2) + " ms", "Total controller / request"],
    ["+" + mem.toFixed(3) + " GiB", "Peak allocated GPU memory"],
    [a.pipeline_s[OFF].toFixed(2) + " / " + a.pipeline_s[ON].toFixed(2) + " s", "ChordEdit pipeline · off / on"],
  ];
  metrics.forEach(([value, description], i) => {
    const x = X + 389 * i;
    label(s, value, x, 184, 379, 81, i === 2 ? 32 : 39, { bold: true, color: C.blue });
    label(s, description, x, 271, 370, 33, 16, { color: C.muted });
  });
  label(s, "Controller breakdown   " + (1000 * a.feature_sec).toFixed(2) + " ms frozen CLIP features  +  " +
    (1000 * a.mlp_sec).toFixed(2) + " ms MLP and selection", X, 329, BW, 44, 19);
  line(s, "Cost separator", X, 395, BW);
  section(s, "Offline · generate and score candidate outputs", X, 426, 800);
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

  const e = newSlide(deck, l.content, l.title, "What Does the Source Image Add?");
  const claims = [
    ["Contribution", "ATC learns to select ChordEdit transport parameters from the image and edit direction while the generator stays frozen."],
    ["Evidence", "ATC varies its actions with low online cost. It shows no consistent gain over Direction-specific tuning."],
    ["Refinement", "Attribute success and visual quality can improve as apparent identity retention falls."],
  ];
  claims.forEach(([heading, body], i) => {
    const y = 150 + i * 100;
    section(e, heading, X, y, 210);
    label(e, body, 278, y - 2, 925, 68, 20, { wrap: "square", vertical: "top" });
  });
  line(e, "Limitations separator", X, 452, BW);
  section(e, "Limitations", X, 472, 200);
  label(e, "120 test requests, one seed, imperfect automatic proxies, unverified audit blinding,\nand no learned direction-only controller ablation.",
    278, 468, 925, 74, 16.5, { wrap: "square", vertical: "top" });
  shape(e, "Closing question background", X, 558, BW, 91, C.tint);
  label(e, "When does image-specific information add value\nbeyond direction-specific parameter selection?",
    X + 20, 565, BW - 40, 75, 22, { bold: true, color: C.blue, align: "center", wrap: "square" });
  note(e, [
    "The action counts confirm nonconstant choices. Without a learned direction-only control, this experiment cannot isolate the contribution of image information from other differences in the decision rule.",
    "Close with the research question on screen.",
  ], ["paper", "uncertainty", "audit", "efficiency"]);
}

async function loadImages(local) {
  const images = new Map();
  if (!local) return images;
  for (const [key, c] of Object.entries(data.cases)) {
    const variants = [...Object.keys(c.variants), ...(key === "timestep" ? [] : ["source"])];
    for (const variant of variants) {
      const name = key + "-" + variant;
      images.set(name, await fs.readFile(path.join(build, "private-images", name + ".png")));
    }
  }
  return images;
}

async function setChartWorkbookFont(deckPath) {
  const pkg = await JSZip.loadAsync(await fs.readFile(deckPath));
  const parts = Object.keys(pkg.files).filter(name => /^ppt\/.*charts\/embeddings\/[^/]+\.xlsx$/u.test(name));
  if (parts.length !== 1) throw new Error("Expected one embedded chart workbook.");
  const workbook = await JSZip.loadAsync(await pkg.file(parts[0]).async("nodebuffer"));
  const stylesPath = "xl/styles.xml";
  const styles = await workbook.file(stylesPath).async("string");
  // The exporter writes an empty default font record for this new chart.
  const patched = styles.replace(/<x:font\s*\/>/u, '<x:font><x:sz val="11"/><x:name val="Arial"/></x:font>');
  if (patched === styles && !styles.includes('val="Arial"')) throw new Error("Unexpected chart workbook font record.");
  workbook.file(stylesPath, patched);
  pkg.file(parts[0], await workbook.generateAsync({ type: "nodebuffer", compression: "DEFLATE" }));
  await fs.writeFile(deckPath, await pkg.generateAsync({ type: "nodebuffer", compression: "DEFLATE" }));
}

async function main() {
  const args = process.argv.slice(2);
  if (args.length !== 1 || !["--public", "--local"].includes(args[0])) throw new Error("Use --public or --local.");
  const local = args[0] === "--local";
  const images = await loadImages(local);
  const deck = Presentation.create({ slideSize: { width: W, height: H } });
  const layout = titleLayouts(deck);
  introduction(deck, layout, images);
  chordedit(deck, layout, images);
  controller(deck, layout);
  supervision(deck, layout);
  protocol(deck, layout);
  results(deck, layout, images);
  qualitative(deck, layout, images);
  end(deck, layout);
  const name = local ? "slides-local" : "slides";
  const candidatePath = path.join(build, name + "-draft.pptx");
  const finalDir = await fs.mkdtemp(path.join(build, "validated-" + name + "-"));
  const finalPath = path.join(finalDir, name + ".pptx");
  await (await PresentationFile.exportPptx(deck)).save(candidatePath);
  await setChartWorkbookFont(candidatePath);
  const requirements = {
    workspaceDir: root, candidatePath, finalPath, pythonExecutable: python,
    integrityValidatorPath: path.join(container, "inspect_presentation_package_integrity.py"),
    layoutValidatorPath: path.join(container, "inspect_presentation_layout_geometry.py"),
    layoutArgs: ["--expected-slide-size-emu", "12192000,6858000", "--validate-bullet-geometry",
      "--require-native-table-slide", "10"],
    explicitTotalSlideCount: 16, requiredNativeTableOwnerSlides: [10], requiredNativeChartOwnerSlides: [12],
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
  const hash = async filename => createHash("sha256").update(await fs.readFile(filename)).digest("hex");
  if (await hash(validated) !== await hash(outputPath)) throw new Error("Published deck differs from the validated bytes.");
  console.log(outputPath);
}

await main();
