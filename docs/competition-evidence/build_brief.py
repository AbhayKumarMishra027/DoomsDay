"""Make the two-page, evidence-based competition brief."""
import argparse
import json
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--commit",required=True,help="Exact deployment or runtime-selection commit")
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--label",default="Candidate branch commit")
    args=cli.parse_args()
    root=Path(__file__).resolve().parent
    evidence=json.loads((root/"report/results.json").read_text(encoding="utf-8"))
    c=Canvas(str(args.output),pagesize=A4,invariant=1)
    c.setTitle("DoomsDay | Final DAgger competition candidate")
    width,height=A4
    ink=colors.HexColor("#142631")
    muted=colors.HexColor("#425862")
    teal=colors.HexColor("#08635A")
    band=colors.HexColor("#E6F3EF")
    body=ParagraphStyle("body",fontName="Helvetica",fontSize=11,leading=16,textColor=ink)

    def page(n,title,subtitle):
        c.setFillColor(teal)
        c.rect(0,height-167,width,167,fill=1,stroke=0)
        c.setFillColor(colors.white)
        c.setFont("Helvetica-Bold",10)
        c.drawString(44,height-43,"YUGAANTAR DEVFORGE  /  TRACK 1  /  COMPETITION CANDIDATE")
        c.setFont("Helvetica-Bold",36)
        c.drawString(44,height-98,title)
        c.setFont("Helvetica",12)
        c.drawString(44,height-128,subtitle)
        c.setFillColor(muted)
        c.setFont("Helvetica",9)
        c.drawString(44,34,"DOOMSDAY  /  OBSERVATION-ONLY NEURAL DOOM AGENT")
        c.drawRightString(width-44,34,str(n))

    def block(y,heading,copy):
        c.setFillColor(teal)
        c.setFont("Helvetica-Bold",15)
        c.drawString(44,y,heading)
        paragraph=Paragraph(escape(copy),body)
        _,h=paragraph.wrap(width-88,400)
        paragraph.drawOn(c,44,y-10-h)
        return y-h-34

    page(1,"DoomsDay","Final DAgger | A compact agent that learns from its mistakes")
    y=block(635,"The problem",
            "Sparse exits hide useful learning signals. The deployed imitation blend explores and fights, "
            "but never finished a fresh procedural episode in the 24-episode final test.")
    y=block(y,"What makes it different",
            "DoomsDay corrects states that its own policy actually visits. A training-only expert labels "
            "combat movement, blocked paths, door approaches, key detours and switch use. There is no "
            "scripted navigation, aiming, or privileged map access in the released agent.")
    y=block(y,"Architecture",
            "A single feedforward spatial model uses circular convolutions over 64 egocentric rays, "
            "masked attention over visible entities, vitals, and previous buttons. A 96-unit fused "
            "representation feeds six categorical heads decoded into the official nine buttons. "
            "No RGB, depth, recurrent state, or ensemble is needed in this checkpoint.")
    y=block(y,"Training methodology",
            "Three corrective-imitation rounds used teacher action probabilities 0.60, 0.25 and 0.00. "
            "Training retained 8,608 original demonstration decisions and added 9,057 corrective labels. "
            "Each round used seven fitting epochs; the recorded collection and fit took 68.56 seconds.")
    y=block(y,"Exact artifact",
            f"{args.label}: {args.commit}. Runtime file: submission/weights/dagger-round-3.pt. "
            "The file is unchanged from research commit 3011503, with its native temperature 0.55 "
            "and fixed action RNG seed 1729. Imitation-v1 remains recoverable at 4afb3d1.")
    assert y>48
    c.showPage()

    page(2,"Measured Results","Independent holdouts, paired episodes, and explicit limitations")
    y=block(635,"What was measured",
            "Each policy played two seeds on each of 12 fresh procedural maps and 12 audited unused "
            "Freedoom II maps. The previously reserved and training-adjacent suites are separate.")
    c.setFillColor(band)
    c.rect(44,y-14,width-88,22,fill=1,stroke=0)
    def metric(y, title, before, after, bold=False):
        c.setFillColor(ink)
        c.setFont("Helvetica-Bold" if bold else "Helvetica",10)
        c.drawString(52,y,title)
        c.drawRightString(406,y,before)
        c.drawRightString(width-52,y,after)
    metric(y-7,"Metric","Imitation-v1","Final DAgger",True)
    y-=31
    p=evidence["suites"]["procedural"]
    u=evidence["suites"]["untouched-public"]
    a,b="imitation_v1","dagger"
    for title,before,after in (
        ("Procedural exits",f"{p[a]['total']['exited']}/24",f"{p[b]['total']['exited']}/24"),
        ("Procedural survival",f"{p[a]['total']['survived']}/24",f"{p[b]['total']['survived']}/24"),
        ("Procedural mean proxy",f"{p[a]['score']:.2f}",f"{p[b]['score']:.2f}"),
        ("Untouched public survival",f"{u[a]['total']['survived']}/24",f"{u[b]['total']['survived']}/24"),
        ("Untouched public mean proxy",f"{u[a]['score']:.2f}",f"{u[b]['score']:.2f}"),
        ("Public CPU act median / p99 (ms)",f"{u[a]['median_ms']:.2f} / {u[a]['p99_ms']:.2f}",
                                             f"{u[b]['median_ms']:.2f} / {u[b]['p99_ms']:.2f}"),
    ):
        metric(y,title,before,after)
        y-=20
    y=block(y-8,"Why this candidate",
            "With linear tier weighting and 25% public-like exposure, the post-hoc competition proxy "
            "gain was +60.14 points versus imitation-v1 (paired 95% interval +44.02 to +75.18). "
            "Final DAgger completed five Tier 2 and two Tier 3 episodes. Round 2 is a plausible "
            "alternative for a gauntlet-dominated scorer; they are not statistically separated.")
    y=block(y,"Limits and deployment",
            "Neither model exited the untouched public maps or the Tier 4 gauntlets. Final traversed "
            "two public doors versus the incumbent's three, so it did not pass the earlier frozen "
            "research rule. Hidden scores and actual tier weights are unknown. Deployment requires "
            "owner approval; the release branch is separate from public main.")
    assert y>48
    c.showPage()
    c.save()


if __name__=="__main__":
    main()
