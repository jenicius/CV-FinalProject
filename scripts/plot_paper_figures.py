"""Build the paper's vector figures from committed results and audit aggregates."""
from __future__ import annotations

import argparse
from pathlib import Path

from reportlab.lib.colors import HexColor, white
from reportlab.pdfgen import canvas

from paper_results import AUDIT_METHODS, OFF, ON, PAPER, automatic_results, efficiency_results, load_scores
from transport_common import read_json

INK = "#162635"
MUTED = "#46596B"
GRID = "#DAE3EB"
NAVY = "#203E61"
TEAL = "#007A75"
ORANGE = "#AB4B1D"
GRAY = "#687B8D"
COLORS = {"original": GRAY, "direction_specific": NAVY, "adaptive": TEAL}
SHORT = {"original": "Orig.", "direction_specific": "Dir.", "adaptive": "ATC"}


def new_pdf(path, width, height):
    pdf = canvas.Canvas(str(path), pagesize=(width, height), invariant=1, pageCompression=1)
    pdf.setTitle(path.stem.replace("_", " ").title())
    pdf.setCreator("ChordEdit figure generation")
    return pdf


def label(pdf, x, y, value, size=8, color=INK, align="left", bold=False):
    pdf.setFillColor(HexColor(color))
    pdf.setFont("Helvetica-Bold" if bold else "Helvetica", size)
    draw = {"left": pdf.drawString, "center": pdf.drawCentredString, "right": pdf.drawRightString}
    draw[align](x, y, value)


def line(pdf, x1, y1, x2, y2, color=GRID, width=0.6, dash=()):
    pdf.setStrokeColor(HexColor(color))
    pdf.setLineWidth(width)
    pdf.setDash(dash)
    pdf.line(x1, y1, x2, y2)
    pdf.setDash()


def arrow(pdf, x, y, end, color=MUTED):
    line(pdf, x, y, end, y, color, 0.8)
    line(pdf, end - 3, y + 2, end, y, color, 0.8)
    line(pdf, end - 3, y - 2, end, y, color, 0.8)


def box(pdf, x, y, width, height, title, detail, fill="#F1F5F9", border="#A7B8C8"):
    pdf.setFillColor(HexColor(fill))
    pdf.setStrokeColor(HexColor(border))
    pdf.setLineWidth(0.8)
    pdf.roundRect(x, y, width, height, 4, stroke=1, fill=1)
    label(pdf, x + width / 2, y + height / 2 + 3, title, 8.5, align="center", bold=True)
    label(pdf, x + width / 2, y + height / 2 - 9, detail, 7.4, MUTED, "center")


def methodology(path):
    pdf = new_pdf(path, 516, 150)
    box(pdf, 4, 106, 67, 31, "Source portrait", "RGB image", "#FFFFFF")
    box(pdf, 4, 64, 67, 31, "Edit direction", "8 directions", "#FFFFFF")
    box(pdf, 88, 106, 77, 31, "Frozen CLIP", "512-D embedding")
    box(pdf, 88, 64, 77, 31, "One-hot", "8-D encoding", "#FFFFFF")
    box(pdf, 190, 85, 74, 31, "Concatenate", "520-D vector", "#FFFFFF")
    box(pdf, 285, 85, 72, 31, "Trainable MLP", "128 / 128 units", "#DDF2EE", TEAL)
    box(pdf, 377, 85, 126, 31, "Select transport action", "Argmax over six pairs", "#FFFFFF")
    arrow(pdf, 71, 121.5, 88)
    arrow(pdf, 71, 79.5, 88)
    for y in (121.5, 79.5):
        line(pdf, 165, y, 176, y, MUTED, 0.8)
        line(pdf, 176, y, 176, 100.5, MUTED, 0.8)
    for before, after in ((176, 190), (264, 285), (357, 377)):
        arrow(pdf, before, 100.5, after)
    box(pdf, 4, 6, 111, 31, "Portrait + prompts", "Source and target text", "#FFFFFF")
    box(pdf, 134, 6, 126, 31, "Frozen ChordEdit", "SD-Turbo latent transport")
    box(pdf, 286, 6, 122, 31, "Optional refinement", "Target-conditioned prediction")
    box(pdf, 432, 6, 71, 31, "Edited image", "Decoded RGB", "#FFFFFF")
    for before, after in ((115, 134), (260, 286), (408, 432)):
        arrow(pdf, before, 21.5, after)
    for x1, y1, x2, y2 in ((440, 85, 440, 66), (440, 66, 197, 66), (197, 66, 197, 38)):
        line(pdf, x1, y1, x2, y2, TEAL, 0.9)
    line(pdf, 194.5, 42, 197, 38, TEAL, 0.9)
    line(pdf, 199.5, 42, 197, 38, TEAL, 0.9)
    label(pdf, 320, 70, "Selected (strength, timestep)", 7.6, TEAL, "center")
    for x1, y1, x2, y2 in ((272, 21.5, 272, 48), (272, 48, 420, 48), (420, 48, 420, 21.5)):
        line(pdf, x1, y1, x2, y2, MUTED, 0.65, (2, 2))
    label(pdf, 346, 51, "Refinement off", 7.3, MUTED, "center")
    pdf.save()


def marker(pdf, x, y, color, shape, filled, size=3.2):
    pdf.setStrokeColor(HexColor(color))
    pdf.setFillColor(HexColor(color) if filled else white)
    pdf.setLineWidth(1.0)
    if shape == "square":
        pdf.rect(x - size, y - size, size * 2, size * 2, stroke=1, fill=1)
    elif shape == "diamond":
        vertices = [(x, y + size + 0.6), (x + size + 0.6, y), (x, y - size - 0.6), (x - size - 0.6, y)]
        p = pdf.beginPath()
        p.moveTo(*vertices[0])
        for vertex in vertices[1:]:
            p.lineTo(*vertex)
        p.close()
        pdf.drawPath(p, stroke=1, fill=1)
    else:
        pdf.circle(x, y, size, stroke=1, fill=1)


def automatic(path, data):
    pdf = new_pdf(path, 248, 166)
    left, right, low, high = 35, 231, 39, 125
    def xval(value):
        return left + (right - left) * (value - 0.25) / 0.52
    def yval(value):
        return low + (high - low) * (value - 0.43) / 0.22
    for tick in (0.3, 0.4, 0.5, 0.6, 0.7):
        x = xval(tick)
        line(pdf, x, low, x, high)
        label(pdf, x, low - 11, f"{tick:.1f}", 8, align="center")
    for tick in (0.45, 0.50, 0.55, 0.60, 0.65):
        y = yval(tick)
        line(pdf, left, y, right, y)
        label(pdf, left - 4, y - 3, f"{tick:.0%}", 8, align="right")
    line(pdf, left, low, right, low, GRAY)
    line(pdf, left, low, left, high, GRAY)
    label(pdf, (left + right) / 2, 14, "Mean ArcFace cosine (valid pairs)", 8.7, align="center")
    label(pdf, left, 132, "Automatic attribute success", 8.5, bold=True)
    shapes = {"original": "circle", "direction_specific": "square", "adaptive": "diamond"}
    for pos, method, title in zip((38, 109, 185), AUDIT_METHODS, ("Orig. / Global", "Direction-specific", "ATC")):
        color, shape = COLORS[method], shapes[method]
        marker(pdf, pos, 157, color, shape, True, 2.2)
        label(pdf, pos + 6, 154, title, 7.7)
        points = [(xval(r["arcface"]), yval(r["success"] / r["n"]))
                  for r in (data["methods"][method][OFF], data["methods"][method][ON])]
        line(pdf, *points[0], *points[1], color, 0.8, (2, 2))
        marker(pdf, *points[0], color, shape, False)
        marker(pdf, *points[1], color, shape, True)
    pdf.save()


def human(path, data):
    pdf = new_pdf(path, 516, 132)
    metrics = (("correct", "Target attribute correct"), ("retained", "Apparent identity retained"),
               ("severe", "Severe artifacts"), ("joint", "Joint satisfactory"))
    low, high = 31, 105
    for index, (key, title) in enumerate(metrics):
        left = 27 + 126 * index
        width = 106
        label(pdf, left, 116, title, 8.7, bold=True)
        for count in (0, 6, 12, 18, 24):
            y = low + (high - low) * count / 24
            line(pdf, left, y, left + width, y)
            if index == 0:
                label(pdf, left - 5, y - 3, str(count), 7.8, align="right")
        for i, method in enumerate(AUDIT_METHODS):
            center = left + 17 + 35 * i
            label(pdf, center, 19, SHORT[method], 8, align="center")
            for condition, offset, color in ((OFF, -10, NAVY), (ON, 1, ORANGE)):
                value = data["methods"][method][condition][key]
                height = (high - low) * value / 24
                pdf.setFillColor(HexColor(color))
                pdf.rect(center + offset, low, 9, height, stroke=0, fill=1)
                label(pdf, center + offset + 4.5, low + height + 3, str(value), 7.2, color, "center")
    label(pdf, 27, 4, "Count out of 24 per policy and condition", 8, MUTED)
    for x, color, name in ((365, NAVY, "Refinement off"), (443, ORANGE, "Refinement on")):
        pdf.setFillColor(HexColor(color))
        pdf.rect(x, 4, 7, 7, stroke=0, fill=1)
        label(pdf, x + 10, 4, name, 7.8)
    pdf.save()


def efficiency(path, results):
    pdf = new_pdf(path, 248, 197)
    data = results["methods"]
    sections = (("Mean ChordEdit pipeline time (s)", 177, 3.2, (0, 1, 2, 3)),
                ("Peak allocated GPU memory (GiB)", 93, 6.5, (0, 2, 4, 6)))
    x0, span = 44, 165
    for title, top, upper, ticks in sections:
        label(pdf, 3, top + 12, title, 8.7, bold=True)
        for tick in ticks:
            x = x0 + span * tick / upper
            line(pdf, x, top - 50, x, top + 1)
            label(pdf, x, top - 60, str(tick), 7.5, align="center")
        for index, method in enumerate(AUDIT_METHODS):
            y = top - 12 - index * 16
            label(pdf, x0 - 5, y + 1, SHORT[method], 8, align="right")
            if upper < 4:
                bars = [(data[method]["pipeline_s"][OFF], y + 3, NAVY),
                        (data[method]["pipeline_s"][ON], y - 3, ORANGE)]
            else:
                bars = [(data[method]["peak_gib"], y, COLORS[method])]
            for value, yy, color in bars:
                pdf.setFillColor(HexColor(color))
                pdf.rect(x0, yy, value * span / upper, 4.5, stroke=0, fill=1)
            if upper >= 4:
                label(pdf, 245, y, f'{data[method]["peak_gib"]:.3f}', 8, align="right")
    a = data["adaptive"]
    feature, mlp = a["feature_sec"] * 1000, a["mlp_sec"] * 1000
    label(pdf, 3, 16, "ATC overhead per request", 8.2, TEAL, bold=True)
    label(pdf, 3, 4, f"CLIP {feature:.2f} ms  |  MLP {mlp:.2f} ms  |  Total {feature + mlp:.2f} ms", 8.2)
    pdf.save()


def actions(path, data):
    pdf = new_pdf(path, 248, 124)
    start, span = 77, 134
    counts = data["actions"]
    total = sum(a["count"] for a in counts)
    label(pdf, 5, 112, "Action pair", 8.3, bold=True)
    label(pdf, start, 112, f"Selections among {total} requests", 8.3, bold=True)
    for index, a in enumerate(counts):
        y = 96 - index * 14
        label(pdf, 5, y, f'({a["lambda"]:.2f}, {a["tau"]:.2f})')
        pdf.setFillColor(HexColor(TEAL if a["lambda"] == 1 else "#70869A"))
        bar = span * a["count"] / 75
        pdf.rect(start, y - 1, bar, 7, stroke=0, fill=1)
        label(pdf, start + bar + 4, y, str(a["count"]), 7.8)
    for tick in (0, 25, 50, 75):
        x = start + span * tick / 75
        line(pdf, x, 16, x, 21)
        label(pdf, x, 5, str(tick), 7.5, align="center")
    line(pdf, start, 21, start + span, 21, GRAY)
    pdf.save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PAPER / "figures")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    requests, scores = load_scores()
    automatic_data = automatic_results(requests, scores)
    methodology(args.output / "methodology.pdf")
    automatic(args.output / "quantitative_automatic.pdf", automatic_data)
    human(args.output / "quantitative_human.pdf", read_json(PAPER / "human_audit_aggregates.json"))
    efficiency(args.output / "quantitative_efficiency.pdf", efficiency_results(requests))
    actions(args.output / "quantitative_actions.pdf", automatic_data)


if __name__ == "__main__":
    main()
