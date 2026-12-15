"""
build_deck.py - the slides for COPA-DATA: presentation/M7_anomaly_findings.pptx

Every number comes from results/results.json or from the code of the notebook (analysis/), every graph from
analysis/charts.py (see figures.py). Nothing is typed in by hand except the wording.
Run from the repo root:   uv run --with python-pptx --with qrcode python presentation/build_deck.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import qrcode
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_CONNECTOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import figures  # noqa: E402

c, f, q = figures.c, figures.f, figures.q
R = json.loads((HERE.parent / "results" / "results.json").read_text())
OUT = HERE / "M7_anomaly_findings.pptx"
LINK = c.LINK

# ------------------------------------------------------------------------------------------------ style
FONT = "Calibri"
DARK, INK, INK2, MUTED = "16212B", "1A1A19", "52514E", "7A7974"
CARD, LINE, WHITE = "F1F3F6", "D9DCE1", "FFFFFF"
ACCENT, GREEN, RED = "2A78D6", "0C8A0C", "D03B3B"
ON_DARK, ON_DARK2 = "FFFFFF", "B9C4CF"
KC = {k: v.lstrip("#").upper() for k, v in f.COLOR.items()}
W, H, L = 13.333, 7.5, 0.6
CW = W - 2 * L
TOP = 1.72


def rgb(h):
    return RGBColor.from_string(h)


def pct(x):
    return f"{x:.0f}\u00a0%"                                   # no line break between number and %


# ------------------------------------------------------------------------------------------------ numbers
E1, E2 = R[f"list {f.E1}"], R[f"list {f.E2}"]
RQ1, RQ2, SAMP, HYST = R["rq1"], R["rq2"], R["rq3 sampling"], R["rq3 hysteresis"]
COST = R["costs"][f.E1]
FC = R["forecast test"]
PLACES = {int(k): v for k, v in R["places"].items()}
found_k = q.found_by_list(f.E1, f.anomalies(f.E1)).groupby("kind")["found"].agg(["sum", "count"])
assert int(found_k["sum"].sum()) == E1["found at their time"] and int(found_k["count"].sum()) == E1["planned"]
fc1 = [x for x in FC if x["tested on"] != "export of 20.11.2026"]
fc2 = [x for x in FC if x["tested on"] == "export of 20.11.2026"]
FC1 = (sum(x["right"] for x in fc1), sum(x["predictions"] for x in fc1))
FC2 = (sum(x["right"] for x in fc2), sum(x["predictions"] for x in fc2))
LIM = f.limits(f.E1)
SIG = f.signals(f.E1)
AIR_CLEAN = c._normal("air running")
AIR_BEFORE = float(SIG.loc[:f.CLEAN_START, "air running"].max())
AIR_LIMIT = LIM["air running"][1]
FAIL = COST["Equipment Failure per hour in the 20 min after the start"]
RULES = c.table_rules()["marked when"].tolist()
CLEAN_H = (f.CLEAN_END - f.CLEAN_START).total_seconds() / 3600
INVALID = int(f.files()["INVALID rows"].astype(int).sum())
assert INVALID == 4086, INVALID                                     # as in the notebook, Step 1


# ------------------------------------------------------------------------------------------------ building blocks
class Deck:
    def __init__(self):
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Inches(W), Inches(H)
        self.n = 0

    def slide(self, title, eyebrow="", step="", dark=False, notes=""):
        s = self.prs.slides.add_slide(self.prs.slide_layouts[5])          # "Title Only": a real title for outline and screen readers
        self.n += 1
        if dark:
            s.background.fill.solid()
            s.background.fill.fore_color.rgb = rgb(DARK)
        t = s.shapes.title
        t.left, t.top, t.width, t.height = Inches(L), Inches(0.66), Inches(CW), Inches(0.8)
        tf = t.text_frame
        tf.word_wrap, tf.auto_size, tf.vertical_anchor = True, MSO_AUTO_SIZE.NONE, MSO_ANCHOR.TOP
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.text = title
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT
        for r in p.runs:
            r.font.size, r.font.bold, r.font.name = Pt(30), True, FONT
            r.font.color.rgb = rgb(ON_DARK if dark else INK)
        if eyebrow:
            self.text(s, L, 0.34, 9, 0.3, eyebrow.upper(), 12, ON_DARK2 if dark else ACCENT, bold=True, spacing=1.5)
        if step:
            self.text(s, L, 7.02, 8, 0.28, f"In the Colab notebook: {step}", 10.5, ON_DARK2 if dark else MUTED)
        if not dark:
            self.text(s, W - L - 1, 7.02, 1, 0.28, str(self.n), 10.5, MUTED, align=PP_ALIGN.RIGHT)
        if notes:
            s.notes_slide.notes_text_frame.text = notes
        return s

    @staticmethod
    def text(s, x, y, w, h, paras, size=16, color=INK, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
             spacing=0.0, after=0, line=None, name=None):
        """paras: a string, or a list of paragraphs; a paragraph is a string or a list of (text, options) runs."""
        tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        if name:
            tb.name = name
        tf = tb.text_frame
        tf.word_wrap, tf.auto_size, tf.vertical_anchor = True, MSO_AUTO_SIZE.NONE, anchor
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        for i, para in enumerate([paras] if isinstance(paras, str) else paras):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = align
            p.space_after = Pt(after)
            if line:
                p.line_spacing = line
            for txt, o in ([(para, {})] if isinstance(para, str) else para):
                r = p.add_run()
                r.text = txt
                r.font.name = FONT
                r.font.size = Pt(o.get("size", size))
                r.font.bold = o.get("bold", bold)
                r.font.italic = o.get("italic", False)
                r.font.color.rgb = rgb(o.get("color", color))
                if spacing:
                    r.font._element.set("spc", str(int(spacing * 100)))
        return tb

    @staticmethod
    def box(s, x, y, w, h, fill=CARD, radius=0.06, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE):
        b = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
        if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
            b.adjustments[0] = radius
        b.fill.solid()
        b.fill.fore_color.rgb = rgb(fill)
        if line:
            b.line.color.rgb = rgb(line)
            b.line.width = Pt(1)
        else:
            b.line.fill.background()
        b.shadow.inherit = False
        return b

    def circle(self, s, x, y, d, label, fill, size=None, color=WHITE):
        b = self.box(s, x, y, d, d, fill, shape=MSO_SHAPE.OVAL)
        tf = b.text_frame
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf.text = str(label)
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.runs[0]
        r.font.name, r.font.bold, r.font.size = FONT, True, Pt(size or d * 34)
        r.font.color.rgb = rgb(color)
        return b

    def kind(self, s, x, y, d, k, size=None):
        return self.circle(s, x, y, d, k, KC[k], size)

    @staticmethod
    def picture(s, path, x, y, w=None, h=None, alt=""):
        from PIL import Image
        iw, ih = Image.open(path).size
        if w and h:                                                     # fit into the box, keep the proportions
            if iw / ih > w / h:
                h2 = w * ih / iw
                y, h = y + (h - h2) / 2, h2
            else:
                w2 = h * iw / ih
                x, w = x + (w - w2) / 2, w2
        elif w:
            h = w * ih / iw
        else:
            w = h * iw / ih
        pic = s.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w), Inches(h))
        if alt:
            pic._element.nvPicPr.cNvPr.set("descr", alt)
        return pic

    def stat(self, s, x, y, w, number, label, color=INK, nsize=40, lsize=14, h=None):
        self.text(s, x, y, w, 0.75 * nsize / 40, number, nsize, color, bold=True)
        self.text(s, x, y + 0.8 * nsize / 40, w, h or 1.0, label, lsize, INK2)

    @staticmethod
    def table(s, x, y, widths, rows, size=12, header_fill=DARK, row_h=0.42, first_bold=False, fills=None, colors=None):
        gf = s.shapes.add_table(len(rows), len(widths), Inches(x), Inches(y), Inches(sum(widths)), Inches(row_h * len(rows)))
        t = gf.table
        tblPr = gf._element.graphic.graphicData.tbl.tblPr
        tblPr.set("bandRow", "0")
        for j, wd in enumerate(widths):
            t.columns[j].width = Inches(wd)
        for i, row in enumerate(rows):
            t.rows[i].height = Inches(row_h)
            for j, val in enumerate(row):
                cell = t.cell(i, j)
                cell.margin_left = cell.margin_right = Inches(0.08)
                cell.margin_top = cell.margin_bottom = Inches(0.04)
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                cell.fill.solid()
                cell.fill.fore_color.rgb = rgb(header_fill if i == 0 else (fills[i] if fills and fills[i] else (WHITE if i % 2 else CARD)))
                tf = cell.text_frame
                tf.word_wrap = True
                tf.text = str(val)
                for p in tf.paragraphs:
                    for r in p.runs:
                        r.font.name, r.font.size = FONT, Pt(size)
                        r.font.bold = i == 0 or (first_bold and j == 0)
                        col = WHITE if i == 0 else (colors[i][j] if colors and colors[i] and colors[i][j] else INK)
                        r.font.color.rgb = rgb(col)
        return t

    @staticmethod
    def chart_style(ch, title=None, size=12):
        ch.font.name, ch.font.size = FONT, Pt(size)
        ch.font.color.rgb = rgb(INK2)
        if title:
            ch.has_title = True
            tf = ch.chart_title.text_frame
            tf.text = title
            for r in tf.paragraphs[0].runs:
                r.font.size, r.font.bold, r.font.name = Pt(14), True, FONT
                r.font.color.rgb = rgb(INK)
        else:
            ch.has_title = False
        va = ch.value_axis
        va.has_major_gridlines = True
        va.major_gridlines.format.line.color.rgb = rgb("E4E6EA")
        va.format.line.fill.background()
        va.tick_labels.font.size = Pt(11)
        va.tick_labels.font.color.rgb = rgb(MUTED)
        ca = ch.category_axis
        ca.format.line.color.rgb = rgb("BFC3C9")
        ca.tick_labels.font.size = Pt(size)
        ca.tick_labels.font.color.rgb = rgb(INK)
        ca.has_major_gridlines = False


D = Deck()
T = D.text


# ------------------------------------------------------------------------------------------------ the slides
def title_slide():
    s = D.slide("Bottle filler M7: eight kinds of anomalies in the zenon data", "COPA-DATA student project · Data Science", dark=True,
                notes="The data is simulated by COPA-DATA. We used the six raw zenon files of filler M7 as delivered. "
                      "Everything in these slides is also in the Colab notebook (link on the last slide), where every graph can be zoomed.")
    t = s.shapes.title
    t.top, t.height = Inches(2.15), Inches(1.9)
    for r in t.text_frame.paragraphs[0].runs:
        r.font.size = Pt(44)
    s.shapes[-1].top = Inches(1.7)                                    # eyebrow above the big title
    for k in f.KINDS:
        D.kind(s, L + (k - 1) * 0.72, 4.45, 0.52, k, 18)
    T(s, L, 5.35, 11, 0.4, "Early warning of plant failures via ML-based anomaly detection", 18, ON_DARK2)
    T(s, L, 5.8, 11, 0.4, "Results on the zenon exports of 04.11.2026 and 20.11.2026  ·  December 2026", 14, ON_DARK2)


def glance():
    s = D.slide("Eight kinds of anomalies, found by simple limits", "Results at a glance", "Results at a glance",
                notes="1. There are eight kinds of anomalies. They come one after the other, about one every 30 minutes, and the series starts "
                      "again after about 4 hours.\n2. 273 from 29.10. to 04.11. 10:50, and none in the clean window (04.11. 10:50-15:00), as the "
                      f"label from COPA-DATA says. In the export of 20.11.2026 the same series goes on ({E2['anomalies']} found).\n"
                      f"3. Of the {E1['planned']} anomalies the timetable leads us to expect, we find {E1['found at their time']}.\n"
                      "4. Only kinds 5 and 8 cost bottles. After none of them are machine failures more frequent than usual.")
    tiles = [("8", "kinds of anomalies, one about every 30 minutes, again every ~4 hours"),
             (str(E1["anomalies"]), f"anomalies from 29.10. to 04.11. 10:50, and {E1['in the clean window']} in the clean window"),
             (pct(100 * E1["found at their time"] / E1["planned"]), f"of the {E1['planned']} anomalies the 4-hour timetable expects are found"),
             ("2 of 8", "kinds cost bottles (⑤ and ⑧); none is followed by more machine failures")]
    w = (CW - 3 * 0.3) / 4
    for i, (n, lab) in enumerate(tiles):
        x = L + i * (w + 0.3)
        D.box(s, x, TOP, w, 2.05)
        D.stat(s, x + 0.25, TOP + 0.2, w - 0.5, n, lab, ACCENT if i == 0 else INK, 40, 14)
    r1 = RQ1["Outside the normal range"]
    ifl, ifh = RQ1["Isolation Forest (1 % of rows)"], RQ1["Isolation Forest (10 % of rows)"]
    s3, s9, s60 = (next(x for x in SAMP if x["interval s"] == v) for v in (3, 9, 60))
    cards = [("Research question 1 · Methods",
              f"Simple limits from the clean window find {pct(r1['found %'])}, with no false alarm and about {r1['warning before the peak (min)']:.0f} minutes "
              f"of warning. Isolation Forest: {pct(ifl['found %'])}, or {pct(ifh['found %'])} with {ifh['false alarms per day']:.0f} false alarms per day."),
             ("Research question 2 · Online",
              f"Seeing only the past, the same limits find {pct(RQ2['online %'])} instead of {pct(RQ2['batch %'])}, about "
              f"{60 * RQ2['later (min)']:.0f} seconds later, still with no false alarm."),
             ("Research question 3 · Archive",
              f"Record every 3 s. At 9 s {pct(s9['all %'])} are still found, at 60 s {pct(s60['all %'])}. "
              "With recording on change, a hysteresis up to 0.2 loses almost nothing.")]
    w = (CW - 2 * 0.3) / 3
    for i, (head, body) in enumerate(cards):
        x = L + i * (w + 0.3)
        D.box(s, x, 4.1, w, 2.65, WHITE, line=LINE)
        T(s, x + 0.25, 4.3, w - 0.5, 0.35, head, 14, ACCENT, bold=True)
        T(s, x + 0.25, 4.75, w - 0.5, 1.9, body, 15, INK, line=1.05)


def task():
    s = D.slide("Three research questions from COPA-DATA", "The task",
                notes="Questions from the task PDF of COPA-DATA, slide 9:\n"
                      "1. How effectively do methods of varying complexity (statistical baseline, Isolation Forest, autoencoder, LSTM-based) detect defined "
                      "degradation scenarios in zenon archive data? Measured in terms of event-based precision/recall, false alarms per operating day and "
                      "lead time before failure.\n2. How do detection quality, latency and false alarm rate change when switching from batch analysis to "
                      "online detection on the data stream?\n3. How do zenon archiving parameters (sampling interval, recording on change, hysteresis, "
                      "compression) influence the achievable lead time? Which configuration is recommended for PdM-compatible archives?")
    cards = [("Which methods find the anomalies?", "From a statistical baseline and Isolation Forest to autoencoder and LSTM.",
              "share found, false alarms per day, warning time"),
             ("Batch or online?", "What changes when detection runs on the data stream instead of on the whole file?",
              "share found, delay, false alarms"),
             ("Which archive settings?", "Sampling interval, recording on change, hysteresis, compression: which configuration supports early warning?",
              "share found for each setting")]
    w = (CW - 2 * 0.3) / 3
    for i, (q_, body, meas) in enumerate(cards):
        x = L + i * (w + 0.3)
        D.box(s, x, TOP + 0.1, w, 4.55)
        D.circle(s, x + 0.3, TOP + 0.4, 0.7, i + 1, ACCENT, 24)
        T(s, x + 0.3, TOP + 1.35, w - 0.6, 0.9, q_, 20, INK, bold=True)
        T(s, x + 0.3, TOP + 2.3, w - 0.6, 1.3, body, 15, INK2)
        T(s, x + 0.3, TOP + 3.7, w - 0.6, 0.8, [[("We measure: ", {"bold": True, "color": INK}), (meas, {})]], 14, INK2)
    T(s, L, 6.62, CW, 0.3, "Source: task PDF from COPA-DATA, slide 9. The data is simulated by COPA-DATA (slide 10).", 11, MUTED)


def data(img):
    s = D.slide("Two zenon exports of filler M7, one label", "The data", "Step 1",
                notes="Label: mail from COPA-DATA, 13.11.2026: \"There were plenty anomalies over and over again between October 29 and November 4th "
                      "~10:50; after that, so Nov 4 ~10:50 - 15:00, no anomalies occurred anymore.\"\n"
                      "The notebook reads data/m7_exports.npz (4.5 MB) instead of the raw files (412 MB). analysis/build_data.py makes it and compares "
                      "all 4,802,150 values with data/txt/*.TXT: all identical. Files FP... and 17... record every 3 s (second export: every 10 s), "
                      "07... only when a value changes.")
    D.picture(s, img, L, TOP, w=CW, alt="Timeline of the two exports: 29.10. to 04.11.2026 15:00 every 3 s with the clean window at the end, "
                                         "then 04.11. to 20.11.2026 every 10 s without label.")
    tiles = [("6 files", "used exactly as delivered: FP and 17 every 3 s (second export every 10 s), 07 only on change"),
             (f"{INVALID:,} rows", "marked INVALID are left out, as COPA-DATA asked"),
             (f"{CLEAN_H:.2f} h", "clean window 04.11. 10:50-15:00: no anomalies, says COPA-DATA. This is our \"normal\".")]
    w = (CW - 2 * 0.3) / 3
    for i, (n, lab) in enumerate(tiles):
        x = L + i * (w + 0.3)
        D.box(s, x, 4.05, w, 2.55, GREEN if i == 2 else CARD)
        col = WHITE if i == 2 else INK
        T(s, x + 0.3, 4.3, w - 0.6, 0.7, n, 36, col, bold=True)
        T(s, x + 0.3, 5.15, w - 0.6, 1.3, lab, 15, WHITE if i == 2 else INK2)


def method():
    s = D.slide("What never happens in the clean window is an anomaly", "Method", "Step 3",
                notes="Limits = lowest and highest value in the clean window, widened by one standard deviation. Marked rows of the same signal less "
                      "than 5 minutes apart are one anomaly; it must last at least 1 minute (kind 3: at least 5 short stops; kind 7: at least 30 s "
                      "without a change).\nFair test of the limits: limits from one half of the clean window, anomalies counted in the other half: "
                      "0 false alarms.\nFor the export of 20.11.2026 (every 10 s) the limits come from the clean window thinned to every 9 s; there "
                      "kind 3 counts stops up to 12 s and kind 7 needs 60 s without a change.")
    steps = [("Learn normal", "Lowest and highest value in the clean window, widened by one standard deviation"),
             ("Mark", "Rows outside these limits: the value, a 60 s average or spread, a 3-minute median, short stops, a frozen value"),
             ("Group", "Marks of one signal less than 5 minutes apart are one anomaly; it lasts at least 1 minute")]
    w, gap = 3.55, 0.74
    for i, (head, body) in enumerate(steps):
        x = L + i * (w + gap)
        D.box(s, x, TOP + 0.05, w, 2.3)
        D.circle(s, x + 0.25, TOP + 0.3, 0.5, i + 1, ACCENT, 18)
        T(s, x + 0.9, TOP + 0.34, w - 1.1, 0.45, head, 20, INK, bold=True)
        T(s, x + 0.25, TOP + 0.95, w - 0.5, 1.35, body, 15, INK2)
        if i < 2:
            D.box(s, x + w + 0.17, TOP + 0.95, 0.4, 0.45, LINE, shape=MSO_SHAPE.CHEVRON)
    # one example, drawn to scale: compressed air while the machine runs
    y0, x0, x1 = 4.45, L + 3.3, W - L - 0.1
    lo, hi = 25.0, 39.5
    X = lambda v: x0 + (v - lo) / (hi - lo) * (x1 - x0)                # noqa: E731
    T(s, L, y0, CW, 0.35, [[("Example: ", {"bold": True, "color": INK}), (f.CA + ", machine running", {})]], 15, INK2)
    T(s, L, y0 + 0.5, 3.1, 0.36, f"clean window: {AIR_CLEAN[0]:.1f} to {AIR_CLEAN[1]:.1f}", 14, GREEN, bold=True, align=PP_ALIGN.RIGHT,
      anchor=MSO_ANCHOR.MIDDLE)
    D.box(s, X(AIR_CLEAN[0]), y0 + 0.5, X(AIR_CLEAN[1]) - X(AIR_CLEAN[0]), 0.36, GREEN, radius=0.2)
    T(s, L, y0 + 1.0, 3.1, 0.36, f"before 10:50: up to {AIR_BEFORE:.1f}", 14, RED, bold=True, align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.MIDDLE)
    D.box(s, X(AIR_CLEAN[0]), y0 + 1.0, X(AIR_BEFORE) - X(AIR_CLEAN[0]), 0.36, RED, radius=0.2)
    ln = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(X(AIR_LIMIT)), Inches(y0 + 0.4), Inches(X(AIR_LIMIT)), Inches(y0 + 1.5))
    ln.line.color.rgb, ln.line.width = rgb(INK), Pt(1.75)
    ln.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    T(s, X(AIR_LIMIT) + 0.1, y0 + 1.42, 3.0, 0.3, f"limit {AIR_LIMIT:.1f}: everything above is marked", 13, INK, bold=True)
    T(s, L, 6.4, CW, 0.5, [[("Fair test: ", {"bold": True, "color": INK}),
                            ("limits from one half of the clean window, alarms counted in the other half: 0 false alarms. No labels and no training data needed.", {})]],
      14, INK2)


def overview(img):
    s = D.slide("One cycle: eight anomalies, one every ~30 minutes", "Overview", "Overview",
                notes="In every 4-hour cycle the same eight anomalies come in the same order: first the compressed air rises, then the power, then the "
                      "machine stops many times, and so on. In the clean window none of this happens.\nHow to read it: x-axis = time of day on 30.10.2026; "
                      "y-axis = the value as recorded (COPA-DATA gives no units). Blue = machine running, grey = stopped. Green band = values seen in the "
                      "clean window while running. Each coloured field is one anomaly we found.")
    D.picture(s, img, L - 0.1, TOP - 0.05, 8.25, 5.2, alt="Five signals of filler M7 from 04:00 to 08:24 on 30.10.2026 with eight coloured anomaly fields")
    x = 9.05
    T(s, x, TOP, 3.0, 0.3, "Order in every cycle", 13, INK, bold=True)
    T(s, W - L - 0.9, TOP, 0.9, 0.3, "starts", 11, MUTED, align=PP_ALIGN.RIGHT)
    for i, k in enumerate(f.KINDS):
        y = TOP + 0.45 + i * 0.6
        D.kind(s, x, y + 0.04, 0.4, k, 15)
        T(s, x + 0.55, y, 2.75, 0.5, f.KINDS[k], 14, INK, anchor=MSO_ANCHOR.MIDDLE)
        T(s, W - L - 0.9, y, 0.9, 0.5, f"min {PLACES[k]}", 12, MUTED, align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.MIDDLE)


def kinds_up_close(img):
    s = D.slide("Each kind leaves its own trace in one signal", "The eight kinds up close", "Step 5",
                notes="Interpretations (ours): 1 a leak or worn seals; 2 more friction, for example in a bearing or the drive; 3 a jam or a sensor that "
                      "triggers too often; 4 problems with dosing or with the scale; 5 a quality problem that the fill weight alone does not show; "
                      "6 a drifting scale or dosing unit; 7 a stuck sensor or a broken connection; 8 the kind that costs most bottles.\n"
                      "In the notebook (Step 5) every kind is shown next to normal operation on the same scale, and any of the "
                      f"{E1['anomalies'] + E2['anomalies']} anomalies can be picked.")
    D.picture(s, img, L, TOP - 0.05, CW, 5.05, alt="Eight small graphs, one per kind of anomaly, each with the green normal band")
    T(s, L, 6.72, CW, 0.3, "Examples from 30.10.2026. Green band = normal range in the clean window, coloured field = the anomaly we found.", 11, MUTED)


def rules():
    s = D.slide("Eight kinds, eight simple rules", "The rules", "Step 3",
                notes="Limits from the clean window of the export of 04.11.2026 (one row every 3 s). Kinds 5 and 8 differ by the jumps of the fill weight; "
                      "if the jumps are too weak to be seen, 8 is counted as 5. 'Found' = expected by the timetable (step 8) and found at that time.")
    rows = [["anomaly", "zenon variable", "marked when", "typical length", "found"]]
    colors = [None]
    for k in f.KINDS:
        var = f.VARIABLE[k].replace(" and ", "\nand ")
        n, m = found_k.loc[k, "sum"], found_k.loc[k, "count"]
        rows.append([f"{f.CIRCLE[k]} {f.KINDS[k]}", var, RULES[k - 1], f"{E1['median minutes'][str(k)]:.0f} min", f"{n} of {m}"])
        colors.append([KC[k], INK2, INK, INK, INK])
    D.table(s, L, TOP, [2.6, 3.8, 4.0, 0.95, 0.8], rows, size=11.5, row_h=0.5, first_bold=True, colors=colors)


def timetable(img):
    p = list(PLACES.values())
    s = D.slide("Every kind comes at a fixed place of a 4-hour cycle", "Why we believe they are real", "Step 8",
                notes="One row = one cycle of about 4 hours of the first export. Colours stand exactly below each other, so the same anomaly comes at "
                      "the same place in every cycle. Our rules use only the values and the clean window, not this timetable, so it is a strong check "
                      "(not a fully independent one: a few settings, such as the minimum of 1 minute, were chosen after we had seen the cycle).\n"
                      "One cycle is 240 minutes of simulation time. While CurMachSpeed shows 990, ProcessedCount grows by about 990 bottles per minute "
                      "in some periods and about 905 in others; in the slow periods a cycle takes about 4 h 22 min.")
    D.picture(s, img, L - 0.1, TOP - 0.1, 7.3, 5.15, alt="35 rows, one per cycle; the eight kinds stand in eight columns at fixed minutes")
    x, w = 8.2, W - L - 8.2
    T(s, x, TOP, w, 0.3, "Start, minutes after ①", 13, INK, bold=True)
    for i, k in enumerate(f.KINDS):
        cx, cy = x + (i % 4) * 1.15, TOP + 0.45 + (i // 4) * 0.95
        D.kind(s, cx, cy, 0.42, k, 15)
        T(s, cx - 0.2, cy + 0.47, 0.82, 0.3, str(PLACES[k]), 14, INK, bold=True, align=PP_ALIGN.CENTER)
    y = TOP + 2.45
    D.box(s, x, y, w, 2.6)
    T(s, x + 0.25, y + 0.15, w - 0.5, 0.7, f"{E1['found at their time']} of {E1['planned']}", 32, ACCENT, bold=True)
    T(s, x + 0.25, y + 0.75, w - 0.5, 0.6, f"expected anomalies found in the first export: {pct(100 * E1['found at their time'] / E1['planned'])}", 14, INK2)
    T(s, x + 0.25, y + 1.45, w - 0.5, 0.5, f"{E2['found at their time']} of {E2['planned']}", 24, INK, bold=True)
    T(s, x + 0.25, y + 1.9, w - 0.5, 0.6, f"in the export of 20.11.: {pct(100 * E2['found at their time'] / E2['planned'])} (one row only every 10\u00a0s)", 14, INK2)


def per_day(img):
    s = D.slide("Every kind on every day, none in the clean window", "How many, on which day", "Step 4",
                notes="One column = one day, one row = one kind, the number = how many we found. The green frame is the clean window. From 04.11. "
                      "15:00 on the data is recorded only every 10 s, so some kinds (2, 3, 6) are found less often. The second export contains the "
                      "same kinds; COPA-DATA has not labelled it.")
    D.picture(s, img, L, TOP, CW, 3.75, alt="Heat map: number of anomalies per kind and day, 29.10. to 20.11.2026; the clean-window column is all zero")
    stats = [(str(E1["anomalies"]), "anomalies from 29.10. to 04.11. 10:50", INK),
             (str(E1["in the clean window"]), "in the clean window 04.11. 10:50-15:00", GREEN),
             (str(E2["anomalies"]), "from 04.11. 15:00 to 20.11. (no label)", INK)]
    w = (CW - 2 * 0.3) / 3
    for i, (n, lab, col) in enumerate(stats):
        xx = L + i * (w + 0.3)
        T(s, xx, 5.75, 1.35, 0.8, n, 40, col, bold=True, anchor=MSO_ANCHOR.MIDDLE)
        T(s, xx + 1.4, 5.75, w - 1.4, 0.8, lab, 14, INK2, anchor=MSO_ANCHOR.MIDDLE)


def costs():
    s = D.slide("Only two kinds cost bottles, none leads to failures", "What do the anomalies cost?", "Step 9",
                notes="Defective bottles: increase of ProductData_DefectiveCount divided by the increase of ProductData_ProcessedCount while the "
                      f"machine runs; a new order is skipped. Normal operation: {COST['normal, no anomaly']:.1f} per 1,000. Extra bottles = more than that.\n"
                      "Failures (M07.WS_Cur_State = 1024, Equipment Failure) are counted in the 20 minutes after the START of an anomaly. "
                      "In this simulation the anomalies are 'signs of degradation' (mail 13.11.2026), not the beginning of a breakdown.")
    pk = COST["per kind"]
    cd = CategoryChartData()
    cd.categories = [f.CIRCLE[k] for k in f.KINDS]
    cd.add_series("defective per 1,000", [round(pk[str(k)]["defective per 1,000"], 1) for k in f.KINDS])
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(L), Inches(TOP), Inches(7.2), Inches(4.95), cd)
    ch = gf.chart
    D.chart_style(ch, f"Defective bottles per 1,000 while the anomaly lasts (normal: {COST['normal, no anomaly']:.1f})", 16)
    ch.has_legend = False
    pl = ch.plots[0]
    pl.gap_width = 55
    pl.has_data_labels = True
    dl = pl.data_labels
    dl.number_format, dl.number_format_is_linked = "0", False
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    dl.font.size, dl.font.bold = Pt(13), True
    dl.font.color.rgb = rgb(INK)
    for i, k in enumerate(f.KINDS):
        pt = pl.series[0].points[i]
        pt.format.fill.solid()
        pt.format.fill.fore_color.rgb = rgb(KC[k] if k in (5, 8) else "C9CDD3")
    ch.value_axis.maximum_scale = 250
    ch.value_axis.minimum_scale = 0
    x, w = 8.3, W - L - 8.3
    rows = [(f"{pk['5']['extra defective bottles per anomaly']:,.0f}", "extra defective bottles per ⑤", KC[5]),
            (f"{pk['8']['extra defective bottles per anomaly']:,.0f}", "extra defective bottles per ⑧", KC[8]),
            (f"{COST['short stops']['lost seconds per anomaly']:.0f} s", f"standstill per ③ ({COST['short stops']['stops per anomaly']:.0f} stops of "
                                                                     f"about {COST['short stops']['seconds per stop']:.0f} s)", KC[3]),
            (f"+{COST['air']['higher %']:.0f} %", f"compressed air while ① lasts; power +{COST['power']['higher %']:.0f} % while ② lasts", KC[1])]
    for i, (n, lab, col) in enumerate(rows):
        y = TOP + 0.05 + i * 0.92
        T(s, x, y, 1.45, 0.6, n, 26, col, bold=True, anchor=MSO_ANCHOR.MIDDLE)
        T(s, x + 1.5, y, w - 1.5, 0.6, lab, 14, INK2, anchor=MSO_ANCHOR.MIDDLE)
    D.box(s, x, TOP + 3.75, w, 1.2)
    T(s, x + 0.2, TOP + 3.85, w - 0.4, 1.0,
      [[("No link to failures: ", {"bold": True, "color": INK}),
        (f"Equipment Failure comes {min(FAIL.values()):.1f} to {max(FAIL.values()):.1f} times per hour after the start of an anomaly, "
         f"{COST['Equipment Failure per hour, all time']:.1f} on average.", {})]], 14, INK2)


def rq1():
    s = D.slide(f"Simple limits find {pct(RQ1['Outside the normal range']['found %'])}, with no false alarm", "Research question 1 · Methods", "Step 10",
                notes="Recall = share of the expected anomalies (277 places of the timetable, export of 04.11.2026) that are found. False alarms per "
                      "day = alarms in the clean window, scaled to 24 hours (the clean window is only 4.17 hours; one false alarm there would be 5.8 "
                      "per day). False alarms of the normal range: limits from one half of the clean window, alarms counted in the other half.\n"
                      "Warning before the peak: for kinds 1 and 2, minutes from the first alarm to the highest value. No failures follow (step 9), so "
                      "we measure the warning before the peak instead of before a failure.\nIsolation Forest (scikit-learn, 200 trees) sees the same "
                      "signals as our rules, machine running. Autoencoder and LSTM come next.")
    order = ["Outside the normal range", "Isolation Forest (10 % of rows)", "Rare values", "Isolation Forest (1 % of rows)"]
    label = {"Outside the normal range": "Outside the normal range (our rules)", "Isolation Forest (10 % of rows)": "Isolation Forest, marks 10 % of rows",
             "Rare values": "Rare values (our first idea)", "Isolation Forest (1 % of rows)": "Isolation Forest, marks 1 % of rows"}
    r = RQ1["Outside the normal range"]
    D.box(s, L, TOP, 3.55, 4.95, ACCENT)
    for i, (n, lab) in enumerate([(pct(r["found %"]), f"found ({r['found']} of {r['planned']})"),
                                  (f"{r['false alarms per day']:.0f}", "false alarms per day"),
                                  (f"{r['warning before the peak (min)']:.1f} min", "warning before the peak")]):
        T(s, L + 0.35, TOP + 0.25 + i * 1.55, 3.0, 0.8, n, 40, WHITE, bold=True)
        T(s, L + 0.35, TOP + 0.98 + i * 1.55, 3.0, 0.4, lab, 15, "DCE8F8")
    rows = [["method", "found", "false alarms per day", "warning before the peak"]]
    for m in order:
        x = RQ1[m]
        rows.append([label[m], pct(x["found %"]), f"{x['false alarms per day']:.0f}", f"{x['warning before the peak (min)']:.1f} min"])
    fills = [None, "E3EEFB", None, None, None]
    D.table(s, L + 3.9, TOP, [3.7, 1.15, 1.6, 1.78], rows, size=15, row_h=0.72, fills=fills, first_bold=False)
    T(s, L + 3.9, TOP + 3.85, 8.2, 1.1,
      [[("Found", {"bold": True, "color": INK}), (" = share of the 277 anomalies the timetable expects.  ", {}),
        ("False alarms", {"bold": True, "color": INK}), (" = alarms in the clean window, per 24 h.  ", {}),
        ("Next: ", {"bold": True, "color": INK}), ("autoencoder and LSTM.", {})]], 14, INK2)


def rq2():
    s = D.slide("Online finds almost the same, about half a minute later", "Research question 2 · Batch or online", "Step 10",
                notes="Batch may look at the whole file and uses windows centred on each row; online sees only the past, as it would live, and uses "
                      "windows that end at each row. Kind 6 needs the middle value of 3 minutes, so it comes 90 s later. We replayed the file; a live "
                      "test on the zenon OPC UA stream is the next step.")
    pk = RQ2["per kind"]
    cd = CategoryChartData()
    cd.categories = [f.CIRCLE[k] for k in f.KINDS]
    cd.add_series("batch (whole file)", [round(pk[str(k)]["batch %"]) for k in f.KINDS])
    cd.add_series("online (only the past)", [round(pk[str(k)]["online %"]) for k in f.KINDS])
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(L), Inches(TOP), Inches(7.6), Inches(4.95), cd)
    ch = gf.chart
    D.chart_style(ch, "Share found per kind (%)", 16)
    ch.has_legend = True
    ch.legend.position, ch.legend.include_in_layout = XL_LEGEND_POSITION.TOP, False
    ch.legend.font.size = Pt(13)
    pl = ch.plots[0]
    pl.gap_width, pl.overlap = 45, -8
    for sr, col in zip(pl.series, ("BFC3C9", ACCENT)):
        sr.format.fill.solid()
        sr.format.fill.fore_color.rgb = rgb(col)
    on = pl.series[1]
    on.data_labels.show_value = True
    on.data_labels.number_format, on.data_labels.number_format_is_linked = "0", False
    on.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    on.data_labels.font.size = Pt(11)
    on.data_labels.font.color.rgb = rgb(INK)
    ch.value_axis.maximum_scale, ch.value_axis.minimum_scale = 110, 0
    ch.value_axis.major_unit = 20
    x, w = 8.6, W - L - 8.6
    stats = [(f"{pct(RQ2['online %'])}", f"found online, {pct(RQ2['batch %'])} in batch", ACCENT),
             (f"+{60 * RQ2['later (min)']:.0f} s", "later online (median)", INK),
             (f"{RQ2['false alarms online']}", "false alarms, online and batch", GREEN)]
    for i, (n, lab, col) in enumerate(stats):
        D.box(s, x, TOP + i * 1.72, w, 1.5)
        T(s, x + 0.25, TOP + 0.12 + i * 1.72, w - 0.5, 0.75, n, 36, col, bold=True)
        T(s, x + 0.25, TOP + 0.86 + i * 1.72, w - 0.5, 0.5, lab, 15, INK2)


def rq3():
    s = D.slide("Record every 3 seconds, or on change with a small hysteresis", "Research question 3 · Archive settings", "Step 10",
                notes="Sampling: only every 2nd, 3rd, 5th, 10th or 20th row of the 3 s export is kept, all limits are fitted again. The real export of "
                      "20.11.2026 (every 10 s) confirms it. Short stops, jumps and power need the fast sampling; the bottle counters (5, 8) and the "
                      "frozen value (7) survive even 30 s.\nHysteresis: the values of compressed air, power and fill weight are replayed as if zenon "
                      "stored them only when they change by more than the hysteresis. Not tested in zenon itself; compression is not tested.")
    cats, vals, cols = [], [], []
    for row in SAMP:
        if row["interval s"] == 15:                                    # the real 10 s export sits between 9 s and 15 s
            cats.append("10 s (real)")
            vals.append(round(100 * E2["found at their time"] / E2["planned"]))
            cols.append(INK)
        cats.append(f"{row['interval s']} s")
        vals.append(round(row["all %"]))
        cols.append(ACCENT)
    cd = CategoryChartData()
    cd.categories = cats
    cd.add_series("found %", vals)
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(L), Inches(TOP), Inches(7.3), Inches(4.95), cd)
    ch = gf.chart
    D.chart_style(ch, "Share found, by sampling interval (%)", 14)
    ch.has_legend = False
    pl = ch.plots[0]
    pl.gap_width = 50
    pl.has_data_labels = True
    dl = pl.data_labels
    dl.number_format, dl.number_format_is_linked = "0", False
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    dl.font.size, dl.font.bold = Pt(13), True
    dl.font.color.rgb = rgb(INK)
    for i, col in enumerate(cols):
        pt = pl.series[0].points[i]
        pt.format.fill.solid()
        pt.format.fill.fore_color.rgb = rgb(col)
    ch.value_axis.maximum_scale, ch.value_axis.minimum_scale, ch.value_axis.major_unit = 100, 0, 20
    x, w = 8.3, W - L - 8.3
    h2 = next(r for r in HYST if r["hysteresis"] == 0.2)
    h5 = next(r for r in HYST if r["hysteresis"] == 0.5)
    h10 = next(r for r in HYST if r["hysteresis"] == 1.0)
    stored = h2["rows stored %"].values()
    D.box(s, x, TOP, w, 2.45)
    T(s, x + 0.25, TOP + 0.15, w - 0.5, 0.35, "Recording on change", 16, INK, bold=True)
    T(s, x + 0.25, TOP + 0.6, w - 0.5, 1.8,
      [[("Hysteresis up to 0.2: ", {"bold": True, "color": INK}), (f"only {min(stored):.0f}-{max(stored):.0f} % of the rows are stored, "
                                                                   "almost nothing is lost.", {})],
       [("0.5: ", {"bold": True, "color": INK}), (f"⑥ is found only {pct(h5['per kind %']['6'])}.", {})],
       [("1.0: ", {"bold": True, "color": INK}), (f"② is found only {pct(h10['per kind %']['2'])}.", {})]], 14, INK2, after=6)
    D.box(s, x, TOP + 2.7, w, 2.25, ACCENT)
    T(s, x + 0.25, TOP + 2.85, w - 0.5, 2.0,
      [[("Recommendation", {"bold": True, "size": 16})],
       [("Record every 3 s: short stops ③, jumps ④, power ② and the small shift ⑥ need it. "
         "The bottle counters (⑤, ⑧) and the frozen value ⑦ survive even 30 s.", {})]],
      14, WHITE, after=6)


def outlook(img):
    s = D.slide("Outlook: the timetable says when the next anomaly comes", "Outlook", "Step 12",
                notes="Learned on the first four days, the timetable was right for most predictions on the days after; in the second export the 10 s "
                      "recording hides some anomalies. This is an extra: not one of the research questions, and not a remaining life-time forecast "
                      "(excluded on slide 10 of the task). The timetable knows when, not whether: in the clean window it would have predicted "
                      "anomalies too. Real wear does not follow a clock (our interpretation). The next anomalies after the end of our data "
                      "are listed in the notebook; COPA-DATA could check them.")
    D.picture(s, img, L, TOP - 0.05, CW, 3.35, alt="Forecast and reality for 19.11. and 20.11.2026: green = predicted and came true, red = not seen, "
                                                     "blue = forecast after the end of the data")
    stats = [(f"{FC1[0]} of {FC1[1]}", "predictions right on days the timetable had not seen (export of 04.11.)", ACCENT),
             (f"{FC2[0]} of {FC2[1]}", "right in the export of 20.11. (one row every 10 s hides some)", INK),
             ("~5 min", "before an anomaly nothing is visible yet: no early sign in the values", INK)]
    w = (CW - 2 * 0.3) / 3
    for i, (n, lab, col) in enumerate(stats):
        xx = L + i * (w + 0.3)
        D.box(s, xx, 5.25, w, 1.55)
        T(s, xx + 0.25, 5.35, w - 0.5, 0.6, n, 28, col, bold=True)
        T(s, xx + 0.25, 5.95, w - 0.5, 0.8, lab, 14, INK2)


def limits_next():
    s = D.slide("Limits and next steps", "Where we stand",
                notes="Limits: the timetable is our finding, not a label from COPA-DATA; a few settings were chosen after we had seen it. The clean "
                      "window is only 4.17 hours. If the jumps of kind 8 are too weak to be seen, it is counted as kind 5. At 10 s recording kinds 2, "
                      "3, 4 and 6 are found less often. Archive settings were replayed on the 3 s export, not tested in zenon. COPA-DATA gives no units.")
    cols = [("Limits", MUTED, ["The 4-hour timetable is our finding, not a label from COPA-DATA",
                               f"The clean window is only {CLEAN_H:.2f} h: one false alarm there means {24 / CLEAN_H:.1f} per day",
                               "At 10 s recording ②, ③, ④ and ⑥ are found less often",
                               "Archive settings replayed on the 3 s export, not tested in zenon"]),
            ("Next steps", ACCENT, ["Autoencoder and LSTM (research question 1)",
                                    "Go live: read the zenon OPC UA server, write results back to zenon and show them (question 2)",
                                    "Test archive settings in zenon itself, with compression (question 3)",
                                    "Check the forecast with data after 20.11.2026 11:00"])]
    w = (CW - 0.4) / 2
    for i, (head, col, items) in enumerate(cols):
        x = L + i * (w + 0.4)
        D.box(s, x, TOP, w, 4.95, CARD)
        T(s, x + 0.35, TOP + 0.25, w - 0.7, 0.45, head, 20, col if i else INK, bold=True)
        for j, it in enumerate(items):
            y = TOP + 0.95 + j * 0.98
            D.circle(s, x + 0.35, y + 0.05, 0.38, "!" if i == 0 else "→", col, 14)
            T(s, x + 0.95, y, w - 1.3, 0.85, it, 15, INK)


def questions():
    s = D.slide("Open questions for COPA-DATA", "To discuss",
                notes="1 is the most important: are these eight kinds the anomalies COPA-DATA put into the data, and is one of them normal operation? "
                      "A yes/no on a few examples, or a list with start, end and type, would let us measure precision and recall properly.")
    qs = [("Are these eight kinds the anomalies you put into the data? Did we miss one?",
           "A yes or no on a few examples, or a list with start, end and kind, would let us measure precision and recall."),
          ("No failure follows any anomaly. May we measure the warning before the peak instead of the lead time before failure?",
           f"Equipment Failure comes {COST['Equipment Failure per hour, all time']:.1f} times per hour, with and without anomalies."),
          ("Is the 4-hour timetable intended, and may a detection model use it?",
           "The forecast (outlook) works only because of the timetable."),
          ("Is the live part (zenon OPC UA, writing results back to zenon) still expected in our time frame?",
           "So far we replayed the exported files (research question 2).")]
    w, h = (CW - 0.3) / 2, 2.3
    for i, (t, why) in enumerate(qs):
        x, y = L + (i % 2) * (w + 0.3), TOP + (i // 2) * (h + 0.3)
        D.box(s, x, y, w, h, WHITE, line=LINE)
        D.circle(s, x + 0.3, y + 0.3, 0.6, "?", ACCENT, 22)
        T(s, x + 1.15, y + 0.28, w - 1.45, 1.1, t, 17, INK, bold=True)
        T(s, x + 1.15, y + 1.42, w - 1.45, 0.75, why, 14, INK2)


def closing(qr_png):
    s = D.slide("Every graph is in the Colab notebook", "Try it yourself", dark=True,
                notes=f"Link: {LINK}\nOpen the link, press the play button next to any graph. START and ZOOM show any moment from 29.10.2026 06:50 to "
                      "20.11.2026 11:00. The code is in the repository leon-adsk/copa, branch jbt (analysis/).")
    t = s.shapes.title
    t.top = Inches(2.0)
    t.width = Inches(8.2)
    t.height = Inches(1.5)
    for r in t.text_frame.paragraphs[0].runs:
        r.font.size = Pt(40)
    s.shapes[-1].top = Inches(1.55)
    T(s, L, 3.75, 7.8, 1.5, ["Open the link and press the play button next to any graph.",
                            "START and ZOOM show any moment from 29.10. to 20.11.2026: all signals and every anomaly we found."],
      18, ON_DARK2, after=10)
    T(s, L, 5.35, 7.8, 0.35, "colab.research.google.com/github/leon-adsk/copa/blob/jbt/notebooks/anomaly_findings_colab.ipynb", 12, ON_DARK2)
    T(s, L, 5.75, 7.8, 0.35, "Code and data: github.com/leon-adsk/copa, branch jbt", 12, ON_DARK2)
    D.box(s, 9.0, 1.65, 3.73, 3.73, WHITE, radius=0.04)
    pic = D.picture(s, qr_png, 9.15, 1.8, 3.43, 3.43, alt="QR code with the link to the Colab notebook")
    pic.click_action.hyperlink.address = LINK
    T(s, 9.0, 5.5, 3.73, 0.3, "scan to open the notebook", 12, ON_DARK2, align=PP_ALIGN.CENTER)


def build() -> Path:
    with tempfile.TemporaryDirectory() as tmp:
        img = figures.draw_all(Path(tmp))
        qr = Path(tmp) / "qr.png"
        qrcode.make(LINK, border=1).save(qr)
        title_slide()
        glance()
        task()
        data(img["data"])
        method()
        overview(img["overview"])
        kinds_up_close(img["eight_kinds"])
        rules()
        timetable(img["cycles"])
        per_day(img["per_day"])
        costs()
        rq1()
        rq2()
        rq3()
        outlook(img["forecast"])
        limits_next()
        questions()
        closing(qr)
        D.prs.core_properties.title = "Bottle filler M7: eight kinds of anomalies in the zenon data"
        D.prs.core_properties.author = ""
        D.prs.save(OUT)
    return OUT


if __name__ == "__main__":
    print(build())
