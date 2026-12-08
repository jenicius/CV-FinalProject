import path from "node:path";
import { createHash } from "node:crypto";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const { mathjax } = require("mathjax-full/js/mathjax.js");
const { TeX } = require("mathjax-full/js/input/tex.js");
const { SVG } = require("mathjax-full/js/output/svg.js");
const { liteAdaptor } = require("mathjax-full/js/adaptors/liteAdaptor.js");
const { RegisterHTMLHandler } = require("mathjax-full/js/handlers/html.js");
const { AllPackages } = require("mathjax-full/js/input/tex/AllPackages.js");

const adaptor = liteAdaptor();
RegisterHTMLHandler(adaptor);
const math = mathjax.document("", {
  InputJax: new TeX({
    packages: AllPackages,
    formatError(_jax, error) { throw error; },
  }),
  OutputJax: new SVG({ fontCache: "none", internalSpeechTitles: false }),
});
const INK_UNITS_PER_EM = 1000;
const PAD = 22;
const vectorMedia = new Map();
const XML_IMAGE_REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image";

const escapeXml = value => value.replace(/[&<>"]/gu, char =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[char]);
const digest = bytes => createHash("sha256").update(bytes).digest("hex");

export function equation(slide, name, latex, x, mid, w, pt, {
  align = "left", color = "#1F2937", display = true,
} = {}) {
  const rendered = adaptor.outerHTML(adaptor.firstChild(math.convert(latex, { display })));
  const box = rendered.match(/\bviewBox="([^"]+)"/u);
  if (!box || /data-mml-node="merror"/u.test(rendered)) throw new Error("Could not typeset " + name + ": " + latex);
  const [vx, vy, rawWidth, rawHeight] = box[1].split(/\s+/u).map(Number);
  const width = rawWidth + 2 * PAD;
  const height = rawHeight + 2 * PAD;
  const scale = (pt * 4 / 3) / INK_UNITS_PER_EM;
  const placedWidth = width * scale;
  const placedHeight = height * scale;
  if (placedWidth > w + 0.5) throw new Error(name + " requires " + Math.ceil(placedWidth) + " px, available " + w);
  const left = align === "center" ? x + (w - placedWidth) / 2 : x;
  const svg = rendered
    .replace(/^<svg[^>]*>/u, '<svg xmlns="http://www.w3.org/2000/svg" width="' + placedWidth.toFixed(4) +
      '" height="' + placedHeight.toFixed(4) + '" viewBox="' + [vx - PAD, vy - PAD, width, height].join(" ") + '">')
    .replaceAll("currentColor", color)
    .replace("</svg>", "<title>" + escapeXml(name) + "</title></svg>");
  const bytes = Buffer.from(svg, "utf8");
  vectorMedia.set(digest(bytes), { name, latex, width: placedWidth });
  slide.images.add({
    blob: bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength),
    contentType: "image/svg+xml", fit: "contain", alt: name,
    position: { left, top: mid - placedHeight / 2, width: placedWidth, height: placedHeight },
  });
}

export async function addEquationFallbacks(pkg, sharp) {
  // Office keeps the SVG in its DrawingML extension and uses the main blip as a
  // compatibility image. The exporter supplies an empty PNG for that blip.
  // Replace it with a 4x fallback while keeping the SVG as the preferred source.
  const slides = Object.keys(pkg.files).filter(part => /^ppt\/slides\/slide\d+\.xml$/u.test(part));
  const fallbacks = new Map();
  for (const part of slides) {
    const pictures = await pkg.file(part).async("string");
    if (!pictures.includes("asvg:svgBlip")) continue;
    const relPart = path.posix.join(path.posix.dirname(part), "_rels", path.posix.basename(part) + ".rels");
    let rels = await pkg.file(relPart).async("string");
    const targets = new Map([...rels.matchAll(/<Relationship\b[^>]*\/>/gu)].map(([tag]) => [
      tag.match(/\bId="([^"]+)"/u)?.[1], tag.match(/\bTarget="([^"]+)"/u)?.[1],
    ]));
    let updated = pictures;
    for (const [picture] of pictures.matchAll(/<p:pic>[\s\S]*?<\/p:pic>/gu)) {
      const svgId = picture.match(/<asvg:svgBlip\b[^>]*\br:embed="([^"]+)"/u)?.[1];
      if (!svgId) continue;
      const target = targets.get(svgId);
      if (!target) throw new Error("Missing embedded SVG relationship " + svgId);
      const svgPath = target.startsWith("/") ? target.slice(1) :
        path.posix.normalize(path.posix.join(path.posix.dirname(part), target));
      const svg = await pkg.file(svgPath).async("nodebuffer");
      const hash = digest(svg);
      const asset = vectorMedia.get(hash);
      if (!asset) throw new Error("Equation SVG differs from its typeset source: " + svgPath);
      const fallbackId = "rEquationFallback" + svgId;
      const fallbackName = "math-fallback-" + hash.slice(0, 20) + ".png";
      if (!fallbacks.has(fallbackName)) {
        const png = await sharp(svg, { density: 288 }).resize({ width: Math.ceil(asset.width * 4) }).png().toBuffer();
        pkg.file("ppt/media/" + fallbackName, png);
        fallbacks.set(fallbackName, png.length);
      }
      if (!rels.includes('Id="' + fallbackId + '"')) {
        const relationship = '<Relationship Id="' + fallbackId + '" Type="' + XML_IMAGE_REL +
          '" Target="../media/' + fallbackName + '" />';
        rels = rels.replace("</Relationships>", relationship + "</Relationships>");
      }
      const amended = picture
        .replace(/(<a:blip\b[^>]*\br:embed=")[^"]+/u, "$1" + fallbackId)
        .replace(/(<p:cNvPr\b[^>]*\bname=")[^"]*"/u,
          "$1" + escapeXml(asset.name) + '" descr="' + escapeXml(asset.latex) + '"');
      updated = updated.replace(picture, () => amended);
    }
    pkg.file(part, updated);
    pkg.file(relPart, rels);
  }
  if (fallbacks.size !== vectorMedia.size) {
    throw new Error("Expected " + vectorMedia.size + " vector equations and fallback images, found " + fallbacks.size);
  }
  return fallbacks.size;
}
