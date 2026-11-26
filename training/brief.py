"""Build the two-page project brief from a measured benchmark JSON."""
import argparse
import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=Path("docs/benchmark.json"))
    parser.add_argument("--external", type=Path, default=Path("docs/freedoom.json"))
    parser.add_argument("--output", type=Path, default=Path("docs/project-brief.pdf"))
    args = parser.parse_args()
    data = json.loads(args.benchmark.read_text(encoding="utf-8"))
    m = data["summary"]
    tiers = sorted({row["tier"] for row in data["episodes"]})
    canvas = Canvas(str(args.output), pagesize=A4)
    canvas.setTitle("DoomsDay | Yugaantar DevForge")
    width, height = A4
    ink = colors.HexColor("#152634")
    muted = colors.HexColor("#456272")
    accent = colors.HexColor("#075D59")
    body = ParagraphStyle("body", fontName="Helvetica", fontSize=11, leading=16, textColor=ink)

    def page(number, title, subtitle):
        canvas.setFillColor(accent)
        canvas.rect(0, height - 177, width, 177, fill=1, stroke=0)
        canvas.setFillColor(colors.white)
        canvas.setFont("Helvetica-Bold", 11)
        canvas.drawString(44, height - 49, "YUGAANTAR DEVFORGE  /  TRACK 1")
        canvas.setFont("Helvetica-Bold", 36)
        canvas.drawString(44, height - 102, title)
        canvas.setFont("Helvetica", 12)
        canvas.drawString(44, height - 133, subtitle)
        canvas.setFillColor(muted)
        canvas.setFont("Helvetica", 9)
        canvas.drawString(44, 34, "DOOMSDAY   /   CAN IT PLAY DOOM?")
        canvas.drawRightString(width - 44, 34, str(number))

    def text(y, heading, content):
        canvas.setFillColor(accent)
        canvas.setFont("Helvetica-Bold", 15)
        canvas.drawString(44, y, heading)
        paragraph = Paragraph(content, body)
        _, h = paragraph.wrap(width - 88, 400)
        paragraph.drawOn(canvas, 44, y - 12 - h)
        return y - h - 38

    page(1, "DoomsDay", "A spatial-recurrent neural agent for partially observable DOOM")
    y = text(632, "Problem and approach",
             "The agent must survive, explore, use doors and reach exits on unfamiliar layouts. "
             "It learns from ViZDoom interaction and deploys under the organizer's observation-only contract.")
    y = text(y, "Unique selling proposition",
             "Circular ray features, entity attention and recurrent memory provide directional context "
             "in a compact policy. A rotation-invariant training bonus rewards physical exploration.")
    col = (width - 88) / 3
    for i, (label, encoder) in enumerate((("64 rays", "Circular convolution"),
                                          ("32 entity slots", "Masked attention"),
                                          ("17 vitals", "Small MLP"))):
        x = 44 + i * col
        canvas.setFillColor(colors.HexColor("#E7F2EF"))
        canvas.roundRect(x, y - 34, col - 7, 37, 4, fill=1, stroke=0)
        canvas.setFillColor(ink)
        canvas.setFont("Helvetica-Bold", 11)
        canvas.drawCentredString(x + (col - 7) / 2, y - 11, label)
        canvas.setFont("Helvetica", 10)
        canvas.drawCentredString(x + (col - 7) / 2, y - 25, encoder)
        canvas.setStrokeColor(accent)
        canvas.line(x + (col - 7) / 2, y - 34, x + (col - 7) / 2, y - 49)
    canvas.setFillColor(accent)
    canvas.roundRect(44, y - 77, width - 95, 28, 4, fill=1, stroke=0)
    canvas.setFillColor(colors.white)
    canvas.setFont("Helvetica-Bold", 11)
    canvas.drawCentredString(width / 2 - 3.5, y - 67,
                            "Fusion + previous action  >  96-unit GRU  >  Actor and critic")
    y = text(y - 106, "Memory and decision",
             "Encoded telemetry and previous buttons enter a 96-unit GRU. A critic predicts return during "
             "training. Six actor heads select three movement axes and the attack, use and weapon buttons. "
             "The GRU resets each map and retains a learned summary rather than an explicit map.")
    text(y, "Training pipeline",
         "Batched engine rollouts feed sequence-based PPO with GAE, clipping and entropy regularization. "
         "The curriculum adds enemies, branching rooms, doors and key dependencies while replaying earlier stages. "
         "Exit and progression rewards are supplemented by collision and damage terms. "
         "We train variants with and without a capped cell-novelty bonus.")
    canvas.showPage()

    page(2, "Measured Results", "Local CPU benchmark on independently seeded procedural layouts")
    members = m.get("members", [])
    names = {"recurrent": "GRU with novelty", "alternate": "GRU without novelty",
             "control": "feedforward"}
    selected = " and ".join(f"{entry['weight']:.0%} {names[entry['run']]} (update {entry['update']})"
                            for entry in members) or f"{m.get('selection', 'standalone')} (update {m['update']})"
    y = text(632, "Checkpoint and test protocol",
             f"Selected on the development proxy: {selected}. The final "
             f"benchmark ran {m['episodes']} episodes from a separate seed range. The public wrapper "
             "supplies observations and the benchmark records privileged metrics outside the policy.")
    canvas.setFont("Helvetica-Bold", 11)
    canvas.setFillColor(accent)
    canvas.drawString(44, y, "Curriculum tier")
    for x, label in [(231, "Exits"), (294, "Survived"), (375, "Keys"), (445, "Doors")]:
        canvas.drawString(x, y, label)
    for tier in tiers:
        y -= 27
        rows = [row for row in data["episodes"] if row["tier"] == tier]
        canvas.setFillColor(ink)
        canvas.setFont("Helvetica", 11)
        canvas.drawString(44, y, str(tier))
        for x, field in [(231, "exit"), (294, "survival"), (375, "keys"), (445, "doors")]:
            canvas.drawString(x, y, f"{sum(row[field] for row in rows)}/{len(rows)}")
    y = text(y - 44, "Efficiency",
             f"{m['parameters']:,} trainable parameters and {m['checkpoint_bytes'] / 1024:.0f} KiB of weights. "
             f"Model-side CPU inference averaged {m['mean_ms']:.2f} ms and peaked at {m['max_ms']:.2f} ms. "
             "The separate organizer validator includes process transport overhead.")
    y = text(y, "Observed gameplay",
             f"Exit rate {m['exit']:.0%}, survival {m['survival']:.0%}, mean coverage {m['coverage']:.1f} cells "
             f"and mean kills {m['kills']:.2f}. The local weighted proxy was {m['proxy']:.2f}. "
             "This experiment measures transfer within the procedural family.")
    if args.external.is_file():
        external = json.loads(args.external.read_text(encoding="utf-8"))["summary"]
        y = text(y, "Public Freedoom transfer",
                 f"{external['exit']:.0%} exits across {external['episodes']} episodes, with "
                 f"{external['doors']:.1f} doors opened and {external['kills']:.1f} kills per episode.")
    text(y, "Limits of the evidence",
         "The hidden leaderboard score is unavailable. A single training seed per variant "
         "and an adaptive curriculum limit how much the ablations can tell us.")
    canvas.save()


if __name__ == "__main__":
    main()
