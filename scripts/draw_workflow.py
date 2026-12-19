"""Draws docs/mirofish_workflow.png: the simple MiroFish workflow, in the same style
as the Market Cycle Agent flowchart.

    python scripts/draw_workflow.py

Needs matplotlib (`pip install -e ".[docs]"`).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle

OUT = Path(__file__).resolve().parents[1] / "docs" / "mirofish_workflow.png"

W, H = 100.0, 235.0
MAIN_X0, MAIN_X1 = 3.0, 73.0
NOTE_X0, NOTE_X1 = 76.5, 99.0
MID = (MAIN_X0 + MAIN_X1) / 2

C_BOX = "#ffffff"
C_NOTE = "#fff0cc"
C_NOTE_EDGE = "#d9b44a"
C_GREEN, C_ORANGE, C_RED, C_BLUE, C_YELLOW = "#c8e6c9", "#ffe0b2", "#ffcdd2", "#bbdefb", "#fff59d"
C_OUT = "#e8eaf6"
EDGE = "#333333"

fig, ax = plt.subplots(figsize=(14.7, 33.8))
ax.set_xlim(0, W)
ax.set_ylim(H, 0)
ax.axis("off")


def box(cx, cy, w, h, text, fc=C_BOX, bold=False, size=8.6, rounded=True):
    style = "round,pad=0.0,rounding_size=1.6" if rounded else "square,pad=0"
    ax.add_patch(
        FancyBboxPatch(
            (cx - w / 2, cy - h / 2), w, h, boxstyle=style,
            fc=fc, ec=EDGE, lw=1.1, zorder=2,
        )
    )
    ax.text(
        cx, cy, text, ha="center", va="center", fontsize=size,
        fontweight="bold" if bold else "normal", zorder=3, linespacing=1.35,
    )


def group(y0, y1, title):
    ax.add_patch(Rectangle((MAIN_X0, y0), MAIN_X1 - MAIN_X0, y1 - y0, fc="white", ec="#555555", lw=1.2, zorder=1))
    ax.text(MAIN_X0 + 1.5, y0 + 2.6, title, fontsize=10, fontweight="bold", va="center", zorder=3)


def arrow(x0, y0, x1, y1):
    ax.annotate(
        "", xy=(x1, y1), xytext=(x0, y0),
        arrowprops=dict(arrowstyle="-|>", color=EDGE, lw=1.2, shrinkA=0, shrinkB=0), zorder=2,
    )


def line(xs, ys):
    ax.plot(xs, ys, color=EDGE, lw=1.2, zorder=2)


def diamond(cx, cy, w, h, text, size=8.8):
    ax.add_patch(
        Polygon([(cx - w / 2, cy), (cx, cy - h / 2), (cx + w / 2, cy), (cx, cy + h / 2)],
                closed=True, fc="white", ec=EDGE, lw=1.1, zorder=2)
    )
    ax.text(cx, cy, text, ha="center", va="center", fontsize=size, zorder=3, linespacing=1.35)


def note(y0, y1, text, link_to=None, size=7.9):
    ax.add_patch(Rectangle((NOTE_X0, y0), NOTE_X1 - NOTE_X0, y1 - y0, fc=C_NOTE, ec=C_NOTE_EDGE, lw=1.0, zorder=1))
    ax.text(NOTE_X0 + 1.2, (y0 + y1) / 2, text, fontsize=size, va="center", ha="left", zorder=3, linespacing=1.35)
    if link_to is not None:
        ax.plot([MAIN_X1, NOTE_X0], [link_to, (y0 + y1) / 2], ls=(0, (3, 3)), color=C_NOTE_EDGE, lw=1.0, zorder=0)


# ---- title and start --------------------------------------------------------
ax.text(MID + 8, 3.5, "MiroFish: How an Event Becomes a Scenario Read (Simple Workflow)",
        ha="center", fontsize=15, fontweight="bold")
ax.add_patch(Circle((MID, 9.5), 1.0, fc="#222222", ec="#222222", zorder=2))
arrow(MID, 10.5, MID, 13.0)

# ---- input -------------------------------------------------------------------
box(MID, 17.2, 62, 8.4,
    "INPUT: an event (title, type, date, direction) + a COVERAGE\n"
    "(whole universe, Nifty 50, one sector or one stock) + an 'as of' date.", size=9)
note(11.5, 25.0,
     "Nothing after the 'as of' date is used and\n"
     "a future date is refused. Sources that only\n"
     "give today's value are marked MISSING for\n"
     "an older date, never silently reused.", link_to=17.2)
arrow(MID, 21.4, MID, 27.5)

# ---- step 1 -------------------------------------------------------------------
group(27.5, 49.0, "STEP 1: Collect data, cut off at the 'as of' date (Python, no LLM)")
xs = [10.0, 24.0, 38.0, 52.0, 66.0]
labels = [
    "Prices\n(Nifty, sectors,\n1,121 stocks, to\nNov 2026)",
    "Macro\n(repo rate, USD/INR,\ncrude, CPI, GDP)",
    "News\n(RSS headlines,\nscored by an LLM)",
    "Corporate events\n(results, dividends,\nsplits)",
    "Context from other\nagents: cycle, breadth,\nprice band, forensics",
]
fills = [C_BOX] * 4 + [C_BLUE]
for x, t, f in zip(xs, labels, fills):
    box(x, 40.5, 12.6, 12.0, t, fc=f, size=8.0)
note(28.0, 48.5,
     "Context chips are for orientation only and\n"
     "never change a number. Each is fetched over\n"
     "HTTP, else built in, else a labelled sample.\n"
     "Market Cycle phase is descriptive: it did\n"
     "not predict returns in testing. Missing\n"
     "inputs show 'not connected'.", link_to=40.5)
arrow(MID, 49.0, MID, 54.5)

# ---- step 2 -------------------------------------------------------------------
group(54.5, 72.0, "STEP 2: Compute the numbers (Python only: same input, same output)")
for x, t in zip([16.5, 38.0, 59.5], [
    "Technical signals\nRSI, EMA, MACD, ADX, ATR",
    "Breadth and sector strength\n% above 50-day average,\nrelative strength",
    "Risk\nVaR, volatility, drawdown,\nliquidity",
]):
    box(x, 64.0, 19.5, 10.5, t, size=8.2)
note(55.0, 71.5,
     "RSI, VaR and similar have exactly one\n"
     "right value, so no LLM computes them.\n"
     "A language model would only add cost\n"
     "and the chance of a plausible wrong number.", link_to=63.0)
arrow(MID, 72.0, MID, 77.5)

# ---- step 3 -------------------------------------------------------------------
group(77.5, 96.0, "STEP 3: Event study and views for the chosen coverage (Python only)")
for x, t, f in zip([16.5, 38.0, 59.5], [
    "Match past events of the\nsame type and direction\n(149 verified events,\n2008 to 2026)",
    "Measure every stock, sector\nand the Nifty at 1, 5, 21\nsessions. Thin stocks are\npulled toward sector, market",
    "View for the coverage:\nplain words, sector map,\nstock table, SCENARIO\nLEVELS (median + band)",
], [C_BOX, C_BOX, C_GREEN]):
    box(x, 87.5, 19.8, 12.0, t, fc=f, size=8.0)
note(78.0, 95.5,
     "Only events whose forward window is\n"
     "complete by the 'as of' date count. Each\n"
     "number shows its sample size and an\n"
     "evidence level (None, Thin, Some, Strong).\n"
     "The study runs once; switching coverage\n"
     "only re-slices it.", link_to=87.5)
arrow(MID, 96.0, MID, 101.5)

# ---- step 4 -------------------------------------------------------------------
group(101.5, 123.0, "STEP 4: Optional AI layer: five reads with direction, conviction and reasons")
xs5 = [10.0, 24.0, 38.0, 52.0, 66.0]
for x, t, f in zip(xs5, [
    "Market regime\n(6 types,\nrule-based prior)",
    "Economist\n(medium term)",
    "Quant trader\n(short term)",
    "Fundamental\nanalyst\n(long term)",
    "Institutional\nbehaviour\n(inferred)",
], [C_BLUE, C_BOX, C_BOX, C_BOX, C_BOX]):
    box(x, 113.5, 12.6, 12.0, t, fc=f, size=8.0)
note(102.0, 122.5,
     "Python computes, the LLM judges.\n"
     "Provider: Gemini, OpenRouter or OpenAI.\n"
     "No key, a failure or a run over 3 min:\n"
     "rule-based fallbacks run instead and the\n"
     "run is labelled offline. Institutional\n"
     "behaviour is inferred, not observed.", link_to=113.5)
arrow(MID, 123.0, MID, 128.5)

# ---- step 5 -------------------------------------------------------------------
group(128.5, 146.0, "STEP 5: Build the scenarios")
box(21.5, 138.5, 27.0, 10.5,
    "LLM chooses:\nprobability, story, triggers,\nwhere in the past-event range", size=8.2)
box(54.5, 138.5, 27.0, 10.5,
    "Python sets the size of the move\nfrom the past-event range\n(25th / median / 75th percentile)", fc=C_GREEN, size=8.2)
note(129.0, 145.5,
     "The LLM cannot invent a move such as\n"
     "'-15% in 21 days'. Its number is clipped\n"
     "to what similar past events did. With\n"
     "no analogues the band is the normal\n"
     "daily volatility instead.", link_to=138.5)
arrow(MID, 146.0, MID, 151.5)

# ---- step 6 -------------------------------------------------------------------
group(151.5, 168.0, "STEP 6: Combine the views and measure disagreement")
box(21.5, 160.5, 27.0, 9.5, "Weighted vote of\nthe experts and regime", size=8.4)
box(54.5, 160.5, 27.0, 9.5, "Disagreement (Shannon entropy)\ncontested = confidence capped at 55%", fc=C_YELLOW, size=8.2)
note(152.0, 167.5,
     "Four people who agree can all be wrong,\n"
     "especially on shared inputs. Agreement\n"
     "is not accuracy, so confidence stays\n"
     "uncalibrated until a backtest says\n"
     "otherwise.", link_to=160.5)
arrow(MID, 168.0, MID, 173.5)

# ---- gate ---------------------------------------------------------------------
diamond(MID, 181.0, 36, 13.0, "Confidence at least 55% ?")
note(173.5, 190.0,
     "The system is allowed to stand aside.\n"
     "'No view stated' is a valid answer.\n"
     "Confidence is the swarm's own raw\n"
     "score, not a probability.", link_to=181.0)
box(14.5, 193.5, 22.0, 8.0, "NO: STAND ASIDE\nno view is stated", fc=C_RED, bold=True, size=8.4)
box(61.5, 193.5, 22.0, 8.0, "YES: state a descriptive read\nstance, sector leans, watch items", fc=C_GREEN, bold=True, size=8.0)
line([MID - 18, 14.5], [181.0, 181.0])
arrow(14.5, 181.0, 14.5, 189.5)
line([MID + 18, 61.5], [181.0, 181.0])
arrow(61.5, 181.0, 61.5, 189.5)
ax.text(MID - 21.5, 179.0, "No", fontsize=8.5, fontweight="bold")
ax.text(MID + 19.5, 179.0, "Yes", fontsize=8.5, fontweight="bold")

# ---- explanation and output -----------------------------------------------------
line([14.5, 14.5], [197.5, 201.5])
line([61.5, 61.5], [197.5, 201.5])
# (the two branches merge below)
line([14.5, 61.5], [201.5, 201.5])
arrow(MID, 201.5, MID, 204.0)
box(MID, 209.0, 66.0, 9.0,
    "STEP 7: Explain\nEvery claim cites its evidence. Caveats, an uncalibrated\nwarning and a disclaimer are added by code, not by the LLM.",
    size=8.6)
arrow(MID, 213.5, MID, 216.0)
box(MID, 220.0, 66.0, 7.0, "OUTPUT: Streamlit dashboard (Scenario levels chart first), HTML report,\nJSON run file with a manifest of hashes", fc=C_OUT, bold=True, size=8.4)
arrow(MID, 223.5, MID, 225.5)
ax.add_patch(Circle((MID, 227.0), 1.2, fc="white", ec="#222222", lw=1.4, zorder=2))
ax.add_patch(Circle((MID, 227.0), 0.7, fc="#222222", ec="#222222", zorder=3))
ax.text(
    MID + 8, 232.0,
    "Honest limits: on the Nifty 2018 to 2026 (21-day calls) the rule path was right 55.6% vs 54.0% for 12-month momentum\n"
    "(no better) and 67.9% for 'always up'; the impact ranking shows no evidence of skill. Research prototype, not investment advice.",
    ha="center", va="center", fontsize=8.4, style="italic", color="#555555", linespacing=1.4,
)

OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=110, bbox_inches="tight", facecolor="white")
print(f"wrote {OUT}")
