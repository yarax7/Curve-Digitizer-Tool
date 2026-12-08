"""Build the research-group presentation (16 Oct 2026) with python-pptx.

Run from Code/:  python docs/presentation/make_deck.py
Numbers come from docs/pipeline_stats.md (regenerate it first if labels changed).
"""
import os

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(HERE, "thesis_update_2026-10-16.pptx")

# Palette: graphite ink, oxide red (the calibration dots of the overlays), steel teal, pale paper
INK = RGBColor(0x1E, 0x29, 0x33)
INK2 = RGBColor(0x52, 0x60, 0x6E)
OXIDE = RGBColor(0xC2, 0x41, 0x2D)
TEAL = RGBColor(0x1F, 0x6F, 0x7A)
TEAL_L = RGBColor(0x9C, 0xC9, 0xCE)
PAPER = RGBColor(0xFF, 0xFF, 0xFF)
TINT = RGBColor(0xF1, 0xF4, 0xF6)
RULE = RGBColor(0xD5, 0xDC, 0xE2)
HEAD, BODY = "Cambria", "Calibri"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
W, H = prs.slide_width, prs.slide_height


def bg(slide, color):
    f = slide.background.fill
    f.solid()
    f.fore_color.rgb = color


def text(slide, x, y, w, h, runs, size=16, color=INK, font=BODY, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, spacing=6, name=None):
    """runs: str, or list of paragraphs; a paragraph is str or list of (text, {opts})."""
    tb = slide.shapes.add_textbox(x, y, w, h)
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    paras = runs if isinstance(runs, list) else [runs]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(spacing)
        parts = para if isinstance(para, list) else [(para, {})]
        for t, o in parts:
            r = p.add_run()
            r.text = t
            r.font.size = Pt(o.get("size", size))
            r.font.bold = o.get("bold", bold)
            r.font.italic = o.get("italic", False)
            r.font.name = o.get("font", font)
            r.font.color.rgb = o.get("color", color)
    return tb


def bullets(slide, x, y, w, h, items, size=16, color=INK):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(9)
        pPr = p._p.get_or_add_pPr()
        pPr.set("marL", str(Emu(Inches(0.25))))
        pPr.set("indent", str(-Emu(Inches(0.25))))
        bu = pPr.makeelement("{http://schemas.openxmlformats.org/drawingml/2006/main}buChar", {"char": "•"})
        pPr.append(bu)
        parts = it if isinstance(it, list) else [(it, {})]
        for t, o in parts:
            r = p.add_run()
            r.text = t
            r.font.size = Pt(o.get("size", size))
            r.font.bold = o.get("bold", False)
            r.font.name = BODY
            r.font.color.rgb = o.get("color", color)
    return tb


def dot(slide, x, y, d=Inches(0.22), color=OXIDE):
    s = slide.shapes.add_shape(MSO_SHAPE.OVAL, x, y, d, d)
    s.fill.solid()
    s.fill.fore_color.rgb = color
    s.line.fill.background()
    return s


def title(slide, t, sub=None):
    """Motif: the red calibration dot of the overlays, before every title."""
    dot(slide, Inches(0.6), Inches(0.62))
    text(slide, Inches(0.95), Inches(0.42), Inches(11.8), Inches(0.75), t, size=34, font=HEAD, bold=True, name="Title")
    if sub:
        text(slide, Inches(0.95), Inches(1.18), Inches(11.8), Inches(0.5), sub, size=16, color=INK2)


def card(slide, x, y, w, h, fill=TINT):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h)
    s.adjustments[0] = 0.06
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    s.line.fill.background()
    s.shadow.inherit = False
    return s


def picture(slide, path, x, y, w=None, h=None):
    p = slide.shapes.add_picture(os.path.join(CODE, path), x, y, w, h)
    p.line.color.rgb = RULE
    p.line.width = Pt(0.75)
    return p


def stat(slide, x, y, w, big, label, color=TEAL):
    text(slide, x, y, w, Inches(0.9), big, size=44, font=HEAD, bold=True, color=color)
    text(slide, x, y + Inches(0.85), w, Inches(0.8), label, size=14, color=INK2)


def footer(slide, n):
    text(slide, Inches(0.6), H - Inches(0.45), Inches(9), Inches(0.3),
         "Figure-to-data extraction · MS AI thesis, UTEP · 16 Oct 2026", size=10, color=INK2)
    text(slide, W - Inches(1.2), H - Inches(0.45), Inches(0.6), Inches(0.3), str(n), size=10, color=INK2, align=PP_ALIGN.RIGHT)


def style_chart(chart, size=12):
    chart.font.size = Pt(size)
    chart.font.name = BODY
    chart.font.color.rgb = INK2


# ---------------------------------------------------------------- 1. title
s = prs.slides.add_slide(BLANK)
bg(s, INK)
dot(s, Inches(0.9), Inches(2.2), Inches(0.36))
text(s, Inches(1.45), Inches(1.9), Inches(11.4), Inches(1.0),
     "From paper figures to training data", size=46, font=HEAD, bold=True, color=PAPER)
text(s, Inches(1.45), Inches(3.25), Inches(10.5), Inches(1.0),
     "Extracting calibrated values from plots, tables and text of scientific papers, with an honest measure of how well it works",
     size=20, color=TEAL_L)
text(s, Inches(1.45), Inches(5.6), Inches(10), Inches(0.8),
     [[("MS in Artificial Intelligence thesis · UTEP", {})], [("Research group update · 16 October 2026", {})]],
     size=16, color=RULE)
s.notes_slide.notes_text_frame.text = (
    "One sentence: I am building a tool that turns the numbers hidden in paper figures into clean data for training "
    "models, and this week I measured how well each part works.")

# ---------------------------------------------------------------- 2. problem
s = prs.slides.add_slide(BLANK)
bg(s, PAPER)
title(s, "The data we need is locked inside figures",
      "Training a property model needs thousands of clean values; papers report most of them as plots")
card(s, Inches(0.6), Inches(1.95), Inches(5.9), Inches(3.75))
text(s, Inches(0.95), Inches(2.2), Inches(5.3), Inches(0.5), "Why it is hard", size=22, font=HEAD, bold=True)
bullets(s, Inches(0.95), Inches(2.85), Inches(5.3), Inches(3.6), [
    "A plot is pixels or drawing commands, not numbers",
    "Axes must be calibrated: which pixel means which value, linear or log, with multipliers like ×10²²",
    "Many curves per plot, named only by a legend",
    "Conditions (temperature, time, cycle) sit in legends and captions",
], size=16)
text(s, Inches(7.0), Inches(2.1), Inches(5.7), Inches(0.5), "Closest published work", size=22, font=HEAD, bold=True)
stat(s, Inches(7.0), Inches(2.75), Inches(2.6), "64 → 14", "papers → data points in Elhuyar (AAAI 2026), which reads text only: “figures were excluded”", OXIDE)
stat(s, Inches(9.9), Inches(2.75), Inches(2.8), "51%", "of real curve figures are exact vector drawings inside the PDF: no estimation needed", TEAL)
text(s, Inches(7.0), Inches(5.0), Inches(5.7), Inches(1.4),
     [[("Goal: ", {"bold": True}), ("a researcher drops papers in, asks for what they need, and gets ready-to-use Excel data with "
       "the source of every value.", {})]], size=16)
footer(s, 2)
s.notes_slide.notes_text_frame.text = (
    "The motivation. Elhuyar is the closest system: agents that turn literature into datasets, but text only. "
    "Figures are where the dense data is. Half the curve figures are vector drawings, which can be read exactly.")

# ---------------------------------------------------------------- 3. pipeline
s = prs.slides.add_slide(BLANK)
bg(s, PAPER)
title(s, "The pipeline: papers in, calibrated data out",
      "Every step is rules and small models that run on one computer; a language model is optional")
steps = [("1", "Find figures", "layout model + crop refinement; classify curves / images / diagrams"),
         ("2", "Read the axes", "tick labels and marks → pixel-to-value calibration, linear or log"),
         ("3", "Extract curves", "vector layer (exact) → LaTeX source → image tracing"),
         ("4", "Context", "legend names, units, conditions, tables, captions"),
         ("5", "Agents check", "checker sends work back; confidence → accept / review / drop")]
x0, y0, cw, ch, gap = Inches(0.6), Inches(2.15), Inches(2.3), Inches(2.55), Inches(0.18)
for i, (n, head, body) in enumerate(steps):
    x = x0 + i * (cw + gap)
    card(s, x, y0, cw, ch, TINT)
    c = s.shapes.add_shape(MSO_SHAPE.OVAL, x + Inches(0.2), y0 + Inches(0.22), Inches(0.5), Inches(0.5))
    c.fill.solid(); c.fill.fore_color.rgb = OXIDE if i == 2 else TEAL; c.line.fill.background()
    c.text_frame.text = n
    for p in c.text_frame.paragraphs:
        p.alignment = PP_ALIGN.CENTER
        for r in p.runs:
            r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(16), True, PAPER, BODY
    text(s, x + Inches(0.2), y0 + Inches(0.9), cw - Inches(0.4), Inches(0.5), head, size=18, font=HEAD, bold=True)
    text(s, x + Inches(0.2), y0 + Inches(1.4), cw - Inches(0.4), Inches(1.1), body, size=14, color=INK2)
card(s, Inches(0.6), Inches(5.0), Inches(12.1), Inches(1.2), RGBColor(0xE4, 0xF0, 0xF1))
text(s, Inches(0.95), Inches(5.2), Inches(11.4), Inches(1.2), [
    [("Output: ", {"bold": True}), ("an Excel workbook (papers, figures, curves, points, tables, review list) and a JSON record per paper. ", {}),
     ("Interfaces: ", {"bold": True}), ("a web app for researchers, a terminal tool for development, and an MCP server so AI agents can call it.", {})]],
    size=16)
footer(s, 3)
s.notes_slide.notes_text_frame.text = (
    "Five steps. The key choice is step 3: use the most exact source the document has. "
    "Vector drawings are read exactly; only real images are traced. The agents check each other and send work back.")

# ---------------------------------------------------------------- 4. exact vs traced
s = prs.slides.add_slide(BLANK)
bg(s, PAPER)
title(s, "Exact where the PDF allows it, traced where it doesn't",
      "Overlays: red dots and thin lines = predicted ticks; coloured lines = extracted curves")
p1 = picture(s, "data/step3_output/0709.0266/fig_p6_1_replot.png", Inches(0.6), Inches(1.95), w=Inches(7.3))
text(s, Inches(0.6), Inches(1.95) + p1.height + Inches(0.15), Inches(7.3), Inches(0.9),
     [[("Vector layer: ", {"bold": True, "color": TEAL}), ("log-log axes and nine marker series named from the legend, read exactly (calibration R² = 1.0)", {})]],
     size=14)
p2 = picture(s, "data/step3_output/2505.00401/fig_p6_1_replot.png", Inches(8.3), Inches(1.95), h=Inches(3.6))
text(s, Inches(8.3), Inches(1.95) + p2.height + Inches(0.15), Inches(4.4), Inches(1.2),
     [[("Image tracing: ", {"bold": True, "color": OXIDE}), ("4 of 6 stress-strain curves found, all with correct names; the black and light-blue curves were missed", {})]],
     size=14)
footer(s, 4)
s.notes_slide.notes_text_frame.text = (
    "Left: a vector figure, the easy and exact case. Right: an image figure from a test paper; "
    "the traced curves sit on the originals, but two curves were missed. That miss rate is the main weakness, see the stats.")

# ---------------------------------------------------------------- 5. ask
s = prs.slides.add_slide(BLANK)
bg(s, PAPER)
title(s, "New: ask for what you need, in words",
      "“extract the mechanical properties”: the tool searches tables, curves and text, and keeps the source of every value")
rows = [("Alloy", "E (GPa)", "YS (MPa)", "UTS (MPa)", "EL (%)", "H (GPa)", "From"),
        ("A01", "229", "487", "839", "25.7", "2.62", "Supp. Table 6, p. 29"),
        ("A02", "220", "537", "829", "20.8", "2.85", "Supp. Table 6, p. 29"),
        ("B01", "230", "539", "1038", "34.6", "2.68", "Supp. Table 7, p. 30"),
        ("D02", "236", "551", "1504", "24", "3.82", "Supp. Table 9, p. 31")]
tbl = s.shapes.add_table(len(rows), len(rows[0]), Inches(0.6), Inches(2.05), Inches(7.6), Inches(2.4)).table
widths = [0.8, 0.95, 1.0, 1.05, 0.9, 0.9, 2.0]
for j, wd in enumerate(widths):
    tbl.columns[j].width = Inches(wd)
for i, r in enumerate(rows):
    for j, v in enumerate(r):
        c = tbl.cell(i, j)
        c.text = v
        c.fill.solid()
        c.fill.fore_color.rgb = INK if i == 0 else (TINT if i % 2 else PAPER)
        for p in c.text_frame.paragraphs:
            p.alignment = PP_ALIGN.LEFT if j in (0, 6) else PP_ALIGN.RIGHT
            for run in p.runs:
                run.font.size = Pt(13)
                run.font.name = BODY
                run.font.bold = i == 0
                run.font.color.rgb = PAPER if i == 0 else INK
text(s, Inches(0.6), Inches(4.6), Inches(7.6), Inches(0.9),
     "Real answer rows (paper 2405.08900, test set): header levels are joined, “E (GPa)” is matched to Young's modulus by "
     "symbol + unit dimension, values are cross-read by a second PDF reader.", size=13, color=INK2)
stat(s, Inches(8.7), Inches(2.0), Inches(2.0), "99%", "precision on the test papers' answer key (410 / 415)", TEAL)
stat(s, Inches(10.8), Inches(2.0), Inches(2.0), "86%", "recall (425 / 492 reported values)", TEAL)
stat(s, Inches(8.7), Inches(3.95), Inches(2.0), "30%", "recall without the one table-rich paper: borderless tables are missed", OXIDE)
stat(s, Inches(10.8), Inches(3.95), Inches(2.0), "60%", "requests understood exactly with a free local model as fallback (rules alone: 50%)", TEAL)
footer(s, 5)
s.notes_slide.notes_text_frame.text = (
    "This is the semi-final goal. Ask works very well when the table is detected, and badly when it isn't: older papers "
    "draw tables without lines. A small local model (Qwen 1.5B) helps understand colloquial requests; it never reads values.")

# ---------------------------------------------------------------- 6. stats + overfitting
s = prs.slides.add_slide(BLANK)
bg(s, PAPER)
title(s, "Measured per step, on papers it was never tuned on",
      "dev = 15 papers the rules were built on · new = 40 recent papers · test = 14 papers frozen this week")
cd = CategoryChartData()
cd.categories = ["Figure detection F1", "Classification accuracy", "Values correct (found curves)", "Curves found per figure (median)"]
cd.add_series("dev", (0.947, 0.806, 0.824, 1.0))
cd.add_series("new", (0.886, 0.719, 0.893, 0.333))
cd.add_series("test", (0.923, 0.873, 0.867, 0.417))
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.6), Inches(1.9), Inches(8.2), Inches(4.7), cd)
ch = gf.chart
style_chart(ch, 12)
ch.has_legend = True
ch.legend.position = XL_LEGEND_POSITION.TOP
ch.legend.include_in_layout = False
ch.legend.font.size = Pt(12)
va = ch.value_axis
va.maximum_scale, va.minimum_scale = 1.0, 0
va.has_major_gridlines = True
va.major_gridlines.format.line.color.rgb = RULE
va.tick_labels.number_format, va.tick_labels.number_format_is_linked = "0%", False
va.format.line.fill.background()
ch.category_axis.format.line.color.rgb = RULE
for ser, col in zip(ch.series, (INK2, TEAL_L, TEAL)):
    ser.format.fill.solid()
    ser.format.fill.fore_color.rgb = col
    ser.data_labels.show_value = True
    ser.data_labels.number_format, ser.data_labels.number_format_is_linked = "0%", False
    ser.data_labels.font.size = Pt(10)
    ser.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
plot = ch.plots[0]
plot.gap_width, plot.overlap = 60, 0
card(s, Inches(9.1), Inches(1.9), Inches(3.6), Inches(4.7), TINT)
text(s, Inches(9.35), Inches(2.1), Inches(3.1), Inches(0.5), "Overfitting, called out", size=20, font=HEAD, bold=True, color=OXIDE)
text(s, Inches(9.35), Inches(2.7), Inches(3.1), Inches(3.8), [
    "Step 1 uses pretrained models: similar in all splits.",
    "Steps 2–3 rules were built on dev: curves found per figure drop from 100% to 33–42% on unseen papers.",
    "Values of the curves that are found stay right (82–89%): the problem is finding curves, not calibrating them.",
    "All labels are provisional (made by an AI model) until a person checks 10%.",
], size=14, spacing=10)
footer(s, 6)
s.notes_slide.notes_text_frame.text = (
    "The professor asked for statistics. Three splits expose overfitting. Detection and classification generalize. "
    "Curve finding does not: 100% median recall on dev, 33-42% on new and test. Calibration of what is found holds up. "
    "Labels are provisional (AI-model-made); a human 10% check is next.")

# ---------------------------------------------------------------- 7. what fails / skills
s = prs.slides.add_slide(BLANK)
bg(s, PAPER)
title(s, "Weak spots, and what the two skills added",
      "Two agent skills were tested by implementing their advice and measuring it")
card(s, Inches(0.6), Inches(1.95), Inches(5.9), Inches(3.6))
text(s, Inches(0.95), Inches(2.15), Inches(5.3), Inches(0.5), "Weak spots", size=22, font=HEAD, bold=True)
bullets(s, Inches(0.95), Inches(2.8), Inches(5.3), Inches(3.7), [
    [("Image tracing ", {"bold": True}), ("finds about 1 in 5 curves: black-and-white, overlapping, dense plots", {})],
    [("Borderless tables ", {"bold": True}), ("are not detected by the PDF reader", {})],
    [("2D maps and renders ", {"bold": True}), ("confused with curve plots (72% accuracy on new papers)", {})],
    [("Units ", {"bold": True}), ("read on about half of the axes that print one", {})],
], size=15)
text(s, Inches(7.0), Inches(2.15), Inches(5.7), Inches(0.5), "scientific-data-extraction", size=20, font=HEAD, bold=True, color=TEAL)
text(s, Inches(7.0), Inches(2.7), Inches(5.7), Inches(1.4),
     "Adopted its confidence ladder and plausibility ranges. Its table-tool advice works: PyMuPDF4LLM reads 35 of 46 missed "
     "table values with almost no false tables. That is next week's fix.", size=14)
pic = picture(s, "data/micro_output/1209.4546/fig_p28_1_particles.png", Inches(7.0), Inches(4.65), w=Inches(2.9))
text(s, Inches(7.0), Inches(4.0), Inches(5.7), Inches(0.5), "tem-image-analyzer", size=20, font=HEAD, bold=True, color=TEAL)
text(s, Inches(10.1), Inches(4.65), Inches(2.6), Inches(2.0),
     "Scale bars: 26/50 read, none wrong. Generic threshold + watershed: outlines plates and noise, not usable as is.",
     size=13)
footer(s, 7)
s.notes_slide.notes_text_frame.text = (
    "Honest weak spots. The data-extraction skill is a good checklist; its table advice gives the clearest next fix. "
    "The TEM skill: scale bar calibration works and is safe, particle segmentation from published micrographs does not, "
    "without per-image-type models.")

# ---------------------------------------------------------------- 8. next + questions
s = prs.slides.add_slide(BLANK)
bg(s, INK)
dot(s, Inches(0.6), Inches(0.62))
text(s, Inches(0.95), Inches(0.42), Inches(11.8), Inches(0.75), "Next steps, and questions for you", size=34, font=HEAD, bold=True, color=PAPER)
text(s, Inches(0.95), Inches(1.6), Inches(5.6), Inches(0.5), "Next", size=22, font=HEAD, bold=True, color=TEAL_L)
bullets(s, Inches(0.95), Inches(2.2), Inches(5.6), Inches(4.0), [
    "Human check of 10% of the labels → thesis-grade numbers",
    "Borderless tables (PyMuPDF4LLM fallback), measured on a fresh test set",
    "Better curve finding on unseen figures: markers, black-and-white plots",
    "One target field and property, then grow the corpus for it",
], size=16, color=PAPER)
text(s, Inches(7.0), Inches(1.6), Inches(5.6), Inches(0.5), "Questions", size=22, font=HEAD, bold=True, color=TEAL_L)
qs = ["Which property and field would make the most useful first training set for this group?",
      "Local model or paid API for understanding requests?",
      "Are particle statistics from micrographs worth a separate effort?"]
for i, q in enumerate(qs):
    y = Inches(2.2) + i * Inches(1.25)
    c = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(7.0), y, Inches(5.7), Inches(1.05))
    c.adjustments[0] = 0.1
    c.fill.solid(); c.fill.fore_color.rgb = RGBColor(0x2B, 0x3A, 0x47); c.line.fill.background()
    text(s, Inches(7.3), y, Inches(5.2), Inches(1.05), q, size=16, color=PAPER, anchor=MSO_ANCHOR.MIDDLE)
text(s, Inches(0.95), H - Inches(0.6), Inches(11), Inches(0.3),
     "Code, statistics and labelling guide: Code/docs/pipeline_stats.md · skills_evaluation.md · labelling_guide.md",
     size=11, color=RULE)
s.notes_slide.notes_text_frame.text = (
    "Close with the asks: the group knows which properties matter for their models. That choice decides the corpus and "
    "the data definition for the first real training set.")

cp = prs.core_properties
cp.author = cp.last_modified_by = "Angel Ramses Salazar Portillo"
cp.title, cp.comments = "Thesis update, 16 October 2026", ""
prs.save(OUT)
print("written", OUT)
