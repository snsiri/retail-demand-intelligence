"""Builds docs/Retail_Intelligence_Explained.pdf: a plain-English guide for readers with no data science background.

Run:  python scripts/explainer_charts.py  then  python scripts/build_explainer_pdf.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, Frame, Image, KeepTogether, NextPageTemplate, PageBreak,
                                PageTemplate, Paragraph, Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parents[1]
IMG = ROOT / "docs" / "explainer" / "img"
OUT = ROOT / "docs" / "Retail_Intelligence_Explained.pdf"

# ---------------------------------------------------------------- fonts & colours
FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
pdfmetrics.registerFont(TTFont("DV", str(FONT_DIR / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DV-B", str(FONT_DIR / "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFont(TTFont("DV-I", str(FONT_DIR / "DejaVuSans-Oblique.ttf")))
pdfmetrics.registerFont(TTFont("DV-BI", str(FONT_DIR / "DejaVuSans-BoldOblique.ttf")))
pdfmetrics.registerFontFamily("DV", normal="DV", bold="DV-B", italic="DV-I", boldItalic="DV-BI")

NAVY = colors.HexColor("#0f172a")
INK = colors.HexColor("#1f2937")
INK2 = colors.HexColor("#5b6578")
ACCENT = colors.HexColor("#0e7490")
BLUE = colors.HexColor("#257de0")
CONCEPT_BG = colors.HexColor("#eef5fe")
CONCEPT_BAR = colors.HexColor("#257de0")
PLAIN_BG = colors.HexColor("#fff6e8")
PLAIN_BAR = colors.HexColor("#f2a600")
RESULT_BG = colors.HexColor("#ebf8f3")
RESULT_BAR = colors.HexColor("#00a07f")
RULE = colors.HexColor("#e5e9f0")

W, H = A4
MARGIN = 20 * mm
CW = W - 2 * MARGIN

base = dict(fontName="DV", textColor=INK, leading=15.2, fontSize=10.2)
ST = {
    "body": ParagraphStyle("body", **base, spaceAfter=7),
    "bullet": ParagraphStyle("bullet", **base, leftIndent=14, bulletIndent=3, spaceAfter=3.5),
    "h1": ParagraphStyle("h1", fontName="DV-B", fontSize=19, leading=24, textColor=NAVY, spaceBefore=2,
                         spaceAfter=4),
    "kicker": ParagraphStyle("kicker", fontName="DV-B", fontSize=8.5, leading=11, textColor=ACCENT,
                             spaceAfter=2),
    "lead": ParagraphStyle("lead", fontName="DV", fontSize=11.2, leading=16.5, textColor=INK2, spaceAfter=10),
    "h2": ParagraphStyle("h2", fontName="DV-B", fontSize=12.5, leading=17, textColor=NAVY, spaceBefore=9,
                         spaceAfter=4),
    "box_t": ParagraphStyle("box_t", fontName="DV-B", fontSize=8.2, leading=11, textColor=INK2, spaceAfter=3),
    "box": ParagraphStyle("box", fontName="DV", fontSize=9.6, leading=14, textColor=INK),
    "cap": ParagraphStyle("cap", fontName="DV-I", fontSize=8.6, leading=12, textColor=INK2, spaceBefore=3,
                          spaceAfter=10),
    "cell": ParagraphStyle("cell", fontName="DV", fontSize=8.9, leading=12, textColor=INK),
    "cellb": ParagraphStyle("cellb", fontName="DV-B", fontSize=8.9, leading=12, textColor=NAVY),
    "cellh": ParagraphStyle("cellh", fontName="DV-B", fontSize=8.4, leading=11, textColor=colors.white),
    "toc": ParagraphStyle("toc", fontName="DV", fontSize=10.5, leading=19, textColor=INK),
    "cover_t": ParagraphStyle("cover_t", fontName="DV-B", fontSize=34, leading=40, textColor=colors.white),
    "cover_s": ParagraphStyle("cover_s", fontName="DV", fontSize=13.5, leading=20,
                              textColor=colors.HexColor("#cfe8ff")),
    "cover_m": ParagraphStyle("cover_m", fontName="DV", fontSize=9.5, leading=14,
                              textColor=colors.HexColor("#94a3b8")),
    "big": ParagraphStyle("big", fontName="DV-B", fontSize=17, leading=20, textColor=NAVY, alignment=TA_CENTER),
    "bigl": ParagraphStyle("bigl", fontName="DV", fontSize=8.2, leading=11, textColor=INK2, alignment=TA_CENTER),
}


# ---------------------------------------------------------------- building blocks
def P(text, style="body"):
    return Paragraph(text, ST[style])


def bullets(items):
    return [Paragraph(t, ST["bullet"], bulletText="•") for t in items]


def box(kind, title, body):
    bg, bar = {"concept": (CONCEPT_BG, CONCEPT_BAR), "plain": (PLAIN_BG, PLAIN_BAR),
               "result": (RESULT_BG, RESULT_BAR)}[kind]
    label = {"concept": "DATA SCIENCE CONCEPT", "plain": "IN PLAIN WORDS", "result": "WHAT WE FOUND"}[kind]
    content = [Paragraph(f"{label}  ·  {title}" if title else label, ST["box_t"])]
    for para in (body if isinstance(body, list) else [body]):
        content.append(Paragraph(para, ST["box"]) if isinstance(para, str) else para)
    t = Table([[content]], colWidths=[CW])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), bg), ("LINEBEFORE", (0, 0), (0, -1), 3, bar),
                           ("LEFTPADDING", (0, 0), (-1, -1), 11), ("RIGHTPADDING", (0, 0), (-1, -1), 11),
                           ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 9)]))
    return KeepTogether([t, Spacer(1, 9)])


def fig(name, caption, width=CW, ext="png", border=False):
    path = IMG / f"{name}.{ext}"
    from PIL import Image as PILImage
    with PILImage.open(path) as im:
        iw, ih = im.size
    img = Image(str(path), width=width, height=width * ih / iw)
    parts = [img]
    if border:
        t = Table([[img]], colWidths=[width])
        t.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.6, RULE), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                               ("RIGHTPADDING", (0, 0), (-1, -1), 0), ("TOPPADDING", (0, 0), (-1, -1), 0),
                               ("BOTTOMPADDING", (0, 0), (-1, -1), 0)]))
        parts = [t]
    return KeepTogether(parts + [Paragraph(caption, ST["cap"])])


def table(rows, widths, header=True, keep=True):
    data = [[Paragraph(str(c), ST["cellh"] if (header and r == 0) else (ST["cellb"] if c_i == 0 else ST["cell"]))
             for c_i, c in enumerate(row)] for r, row in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    style = [("VALIGN", (0, 0), (-1, -1), "TOP"), ("LINEBELOW", (0, 0), (-1, -1), 0.5, RULE),
             ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 6),
             ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]
    if header:
        style += [("BACKGROUND", (0, 0), (-1, 0), NAVY)]
    for r in range(1 if header else 0, len(rows)):
        if r % 2 == 0:
            style.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#f7f9fc")))
    t.setStyle(TableStyle(style))
    return KeepTogether([t, Spacer(1, 10)]) if keep else t


def stats(items):
    """A row of big numbers."""
    cells = [[Paragraph(v, ST["big"]), Paragraph(lbl, ST["bigl"])] for v, lbl in items]
    t = Table([[c for c in cells]], colWidths=[CW / len(items)] * len(items))
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f4f7fb")),
                           ("LINEAFTER", (0, 0), (-2, -1), 0.6, colors.white),
                           ("TOPPADDING", (0, 0), (-1, -1), 9), ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
                           ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
    return KeepTogether([t, Spacer(1, 9)])


def section(num, title, lead):
    return [PageBreak(), P(f"PART {num}", "kicker"), P(title, "h1"), P(lead, "lead")]


# ---------------------------------------------------------------- page decoration
def cover_page(canvas, doc):
    canvas.saveState()
    canvas.setFillColor(NAVY)
    canvas.rect(0, 0, W, H, fill=1, stroke=0)
    canvas.setFillColor(colors.HexColor("#22d3ee"))
    canvas.rect(MARGIN, H - 46 * mm, 22 * mm, 1.6 * mm, fill=1, stroke=0)
    canvas.restoreState()


def normal_page(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(RULE)
    canvas.setLineWidth(0.6)
    canvas.line(MARGIN, H - 13 * mm, W - MARGIN, H - 13 * mm)
    canvas.setFont("DV", 7.8)
    canvas.setFillColor(INK2)
    canvas.drawString(MARGIN, H - 11 * mm, "Retail Intelligence, explained")
    canvas.drawRightString(W - MARGIN, 10 * mm, f"{doc.page}")
    canvas.drawString(MARGIN, 10 * mm, "Data: UCI Online Retail II · all figures computed by the project")
    canvas.restoreState()


# ---------------------------------------------------------------- content
def build():
    s = []

    # ---------------- cover
    s += [Spacer(1, 40 * mm), P("Retail Intelligence,<br/>explained", "cover_t"), Spacer(1, 6 * mm),
          P("How two years of a shop's sales records were turned into customer groups, demand forecasts, "
            "stock decisions and an interactive dashboard – and the data science ideas behind each step, "
            "written for someone who has never studied any of it.", "cover_s"), Spacer(1, 12 * mm)]
    s.append(fig("shot_overview_dark", "", width=CW, ext="jpg"))
    s += [Spacer(1, 4 * mm),
          P("A plain-English guide to the Retail Sales Intelligence and Demand Forecasting Platform<br/>"
            "Dataset: UCI Online Retail II (a UK online gift wholesaler, Dec 2009 – Dec 2011). "
            "Currency: pounds sterling (£).", "cover_m"),
          NextPageTemplate("normal"), PageBreak()]

    # ---------------- contents
    s += [P("What is inside", "h1"), Spacer(1, 4)]
    toc = ["1.  The one-minute version", "2.  Why build this? The questions a shop needs answered",
           "3.  The raw material: what the data looks like", "4.  Step 1 – Cleaning: making the data trustworthy",
           "5.  Step 2 – Exploring: what the numbers say on their own",
           "6.  Step 3 – Customer groups: who buys, and how valuable are they?",
           "7.  Step 4 – Forecasting: what will sell next, and how sure are we?",
           "8.  Step 5 – Stock decisions: turning forecasts into orders",
           "9.  Step 6 – Bought together: hidden bundles in the baskets",
           "10. Insights written in plain English", "11. The dashboard: putting it in people's hands",
           "12. Behind the scenes: making it reliable and repeatable", "13. Honest limitations",
           "14. Glossary"]
    s += [P(t, "toc") for t in toc]
    s.append(Spacer(1, 10))
    s.append(box("plain", "How to read this guide", [
        "Each part answers three questions: <b>what</b> was done, <b>why</b> it was done, and <b>how</b> it "
        "works. Blue boxes explain a data science idea the first time it appears. Yellow boxes restate the idea "
        "in everyday words. Green boxes show what the analysis actually found in this shop's data.",
        "You can read Part 1 alone for the summary, or jump to any step. Every term in <b>bold</b> is also in "
        "the glossary at the end."]))

    # ---------------- 1. one minute
    s += section(1, "The one-minute version",
                 "A shop keeps a record of every item it sells. This project reads two years of those records "
                 "and turns them into answers the shop can act on.")
    s.append(P("The shop is a UK-based online business that sells gifts and homeware – cake stands, lunch bags, "
               "fairy lights, Christmas decorations – mostly to other businesses that resell them. Every line on "
               "every invoice was recorded: what was bought, how many, at what price, by whom, when, and from "
               "which country. That is just over a million lines."))
    s.append(fig("pipeline", "The journey of the data, left to right. Each box is one part of this guide.", width=CW * 0.7))
    s.append(P("The project works through that journey in order:"))
    s += bullets([
        "<b>Clean</b> the records so mistakes, returns and duplicates don't distort the answers.",
        "<b>Explore</b> them to find the big patterns: the Christmas peak, the few products that earn most of "
        "the money.",
        "<b>Group customers</b> by how recently, how often and how much they buy, so each group can be treated "
        "differently.",
        "<b>Forecast</b> how many units of the 50 most important products will sell in each of the next four "
        "weeks, with an honest range of uncertainty.",
        "<b>Decide</b> how much stock to order, by replaying past weeks to see which approach would have cost "
        "least.",
        "<b>Show</b> all of it in an interactive dashboard that anyone can click through, in light or dark "
        "mode, on a laptop or a phone."])
    s.append(stats([("£18.9M", "revenue in the data"), ("1.0M", "clean sales lines"), ("5,845", "known customers"),
                    ("4,706", "products"), ("43", "countries")]))
    s.append(box("result", "The headline findings", [
        "• <b>November sells 1.82 times an average month</b>; February only 0.66 times. Christmas stock has to "
        "arrive by early autumn.<br/>"
        "• <b>20% of customers bring 74% of the revenue.</b> A further 1,444 once-valuable customers have gone "
        "quiet; together they used to spend about £1.9M a year.<br/>"
        "• <b>The best forecasting method was a fairly simple statistical one</b> (ETS). It beat the "
        "\"average of the last 12 weeks\" by 4.8%, and the difference is statistically reliable. The "
        "machine-learning models were not reliably better than that simple average.<br/>"
        "• <b>The most accurate forecast is not automatically the cheapest way to order stock.</b> Because an "
        "empty shelf costs far more than a spare box, a method that rarely forecasts too low saved 20% in stock "
        "costs, even though it was less accurate."]))

    # ---------------- 2. why
    s += section(2, "Why build this? The questions a shop needs answered",
                 "Data science is only useful if it answers a real question. Before touching the data, the "
                 "project wrote down the decisions the shop has to make.")
    s.append(table([
        ["Question", "Why it matters", "Where it is answered"],
        ["Which customers are most valuable, and which are drifting away?",
         "Keeping a good customer is cheaper than finding a new one. Knowing who is slipping lets the shop act "
         "before they are gone.", "Part 6 – Customer groups"],
        ["How much of each product will sell in the coming weeks?",
         "Ordering too little means empty shelves and lost sales; ordering too much ties up cash in boxes in a "
         "warehouse.", "Part 7 – Forecasting"],
        ["How much stock should we order, and which products are risky?",
         "A forecast is only useful once it becomes an order quantity. Some products are both valuable and "
         "hard to predict, and need closer attention.", "Part 8 – Stock decisions"],
        ["What do customers buy together?",
         "Natural pairs suggest bundles, cross-selling and where to place products on the website.",
         "Part 9 – Bought together"],
        ["What is changing, and what should we look at first?",
         "Busy managers need the few findings that matter, in sentences, not a hundred charts.",
         "Parts 5, 10 and 11"],
    ], [CW * 0.32, CW * 0.45, CW * 0.23]))
    s.append(box("concept", "Descriptive, predictive and prescriptive analytics", [
        "Data work is often described in three levels. <b>Descriptive</b> analytics says what happened (sales "
        "rose 2.5% last year). <b>Predictive</b> analytics estimates what will happen (about 1,100 cake stands "
        "will sell next month). <b>Prescriptive</b> analytics recommends what to do (order 829 cake stands "
        "now). This project does all three, in that order, because each level depends on the one before."]))
    s.append(box("plain", "", "Looking back, looking ahead, and then deciding. A weather report, a weather "
                              "forecast, and the advice to take an umbrella."))

    # ---------------- 3. data
    s += section(3, "The raw material: what the data looks like",
                 "The data is a public dataset called <b>Online Retail II</b>, published by the UCI Machine "
                 "Learning Repository. It holds every transaction of a real UK online retailer between "
                 "1 December 2009 and 9 December 2011.")
    s.append(P("A <b>dataset</b> is just a big table. Each <b>row</b> is one line on one invoice, and each "
               "<b>column</b> is one fact about that line. Here are three real rows, slightly shortened:"))
    s.append(table([
        ["Invoice", "Code", "Description", "Qty", "Date and time", "Price", "Cust. ID", "Country"],
        ["489434", "85048", "15CM Christmas glass ball 20 lights", "12", "01 Dec 2009 07:45", "£6.95", "13085",
         "United Kingdom"],
        ["489434", "79323P", "Pink cherry lights", "12", "01 Dec 2009 07:45", "£6.75", "13085", "United Kingdom"],
        ["489434", "79323W", "White cherry lights", "12", "01 Dec 2009 07:45", "£6.75", "13085", "United Kingdom"],
    ], [CW * 0.11, CW * 0.11, CW * 0.24, CW * 0.06, CW * 0.14, CW * 0.08, CW * 0.11, CW * 0.15]))
    s.append(P("From these columns the project adds a few of its own. <b>Revenue</b> is quantity times price "
               "(12 × £6.95 = £83.40). A <b>category</b> such as \"Christmas & Seasonal\" or \"Bags & Storage\" "
               "is assigned from keywords in the description, because the original data has no categories."
               .replace("&", "&amp;")))
    s.append(stats([("1,067,371", "rows as delivered"), ("738 days", "of trading"), ("22.8%", "rows with no customer ID"),
                    ("£", "all prices in pounds")]))
    s.append(box("concept", "Structured data, and why missing values matter", [
        "Data that fits neatly into rows and columns is called <b>structured data</b>. Even tidy data has gaps. "
        "Here, almost a quarter of rows have no customer number – these are \"guest\" purchases. They still "
        "count towards sales and forecasts, but they cannot be used to study individual customers. Deciding "
        "what to do with missing values, rather than silently ignoring them, is one of the first jobs in any "
        "analysis."]))
    s.append(box("plain", "Why pounds?", "The shop is British and the dataset records prices in pounds "
                                           "sterling. Converting to another currency would add an exchange rate "
                                           "that the original business never used, so every amount stays in £."))

    # ---------------- 4. cleaning
    s += section(4, "Step 1 – Cleaning: making the data trustworthy",
                 "Real records contain mistakes, test entries, refunds and duplicates. If they are left in, "
                 "every answer built on top is quietly wrong. Data scientists often say: garbage in, garbage "
                 "out.")
    s.append(P("<b>What was done.</b> Six rules were applied in a fixed order, and every row removed was counted "
               "and logged, so anyone can check the decisions:"))
    s.append(fig("cleaning", "How many rows each cleaning rule removed. In total 64,616 rows (6%) were set aside, "
                             "leaving 1,002,755 clean sales lines.", width=CW * 0.75))
    s += bullets([
        "<b>Exact duplicates</b> (34,337 rows): the same line recorded twice, usually a double scan.",
        "<b>Cancellations and returns</b> (19,104): invoices starting with the letter C are refunds. They are "
        "moved to their own table rather than deleted, because returns are interesting in themselves "
        "(3.8% of product sales were returned).",
        "<b>Zero or negative quantities and prices</b> (6,019): stock corrections and free items, not sales.",
        "<b>Non-product codes</b> (4,699): postage, bank charges, manual adjustments and test codes.",
        "<b>Extreme outliers</b> (457): an <b>outlier</b> is a value far from the rest. Here, single lines of "
        "more than 720 units – the top 0.05%, a threshold computed from the data rather than guessed – are "
        "one-off bulk deals that would distort weekly patterns."])
    s.append(box("concept", "Data validation", [
        "After cleaning, the pipeline runs 15 automatic <b>validation checks</b>: required columns are present, "
        "dates really are dates, every quantity and price is positive, no refunds remain, and there is at least "
        "a full year of data (you cannot learn a yearly pattern from less). If a serious check fails, the whole "
        "process stops instead of producing misleading results."]))
    s.append(box("plain", "", "Like checking a pile of receipts before doing your accounts: throw away the "
                              "duplicates, set the refunds aside in their own pile, and don't count the postage "
                              "slips as purchases."))

    # ---------------- 5. exploring
    s += section(5, "Step 2 – Exploring: what the numbers say on their own",
                 "Before building any model, a data scientist looks at the data from many angles. This is called "
                 "exploratory data analysis, and it often produces the most useful findings of all.")
    s.append(fig("monthly", "Revenue for every month. Sales climb from September and peak in November, then "
                            "fall back. The last point is low only because the data stops on 9 December 2011."))
    s.append(box("concept", "Seasonality", [
        "<b>Seasonality</b> is a pattern that repeats on a calendar: every year, every week or every day. The "
        "chart below compares each month with an average month. A value of 1.82 means November sells 82% more "
        "than a typical month. Seasonality matters for forecasting (Part 7): a model that ignores it will be "
        "surprised by Christmas every single year."]))
    s.append(fig("seasonality", "Seasonality index, using the months that appear in both full years."))
    s.append(fig("pareto", "Products ranked from best seller to worst. The curve rises steeply, then flattens.",
                 width=CW * 0.62))
    s.append(box("concept", "The Pareto principle and ABC analysis", [
        "The <b>Pareto principle</b> (the \"80/20 rule\") says a small share of causes produces most of the "
        "effect. Here, 22% of the 4,706 products earn 80% of the revenue. <b>ABC analysis</b> uses this to sort "
        "products: <b>A</b> items (the top 80% of revenue) deserve careful forecasting and stock control; "
        "<b>C</b> items (the last 5%) can run on simple rules. That is why the forecasting in Part 7 focuses on "
        "the 50 biggest products."]))
    s.append(box("result", "Other things exploration revealed", [
        "• Revenue grew <b>2.5%</b> from January–November 2010 to January–November 2011. Bags & Storage grew "
        "23%; Garden & Outdoor fell 27%.<br/>"
        "• Australia was the fastest-growing export market (about £105k more than the year before).<br/>"
        "• <b>72%</b> of customers ordered more than once, and an average order contains 26 different "
        "products – this is a wholesaler, not a gift shop for individuals.<br/>"
        "• The busiest hour is around midday, and there is almost no trade on Saturdays.".replace("&", "&amp;")]))

    # ---------------- 6. customers
    s += section(6, "Step 3 – Customer groups: who buys, and how valuable are they?",
                 "Treating every customer the same wastes effort. The aim here is to find a small number of "
                 "groups whose members behave alike, so each group can get the right message.")
    s.append(P("<b>What was measured.</b> For each of the 5,845 known customers, three numbers were calculated – "
               "a classic marketing method called <b>RFM</b>:"))
    s += bullets([
        "<b>Recency</b> – how many days since their last order. Recent buyers are more likely to buy again.",
        "<b>Frequency</b> – how many separate orders they have placed.",
        "<b>Monetary value</b> – how much they have spent in total."])
    s.append(P("<b>How the groups were found.</b> Instead of inventing rules by hand (\"anyone who spent over "
               "£1,000 is a VIP\"), the computer was asked to find the natural groups itself, using an algorithm "
               "called <b>k-means clustering</b>."))
    s.append(box("concept", "Clustering and k-means (unsupervised learning)", [
        "<b>Clustering</b> means grouping things so that members of a group are similar to each other and "
        "different from other groups. It is called <b>unsupervised learning</b> because nobody tells the "
        "computer the right answer in advance – there is no list of \"true\" customer types to copy.",
        "<b>k-means</b> works like this: pick <i>k</i> starting points; assign every customer to the nearest "
        "point; move each point to the middle of its customers; repeat until nothing changes. Before that, the "
        "three RFM numbers are put on comparable scales (spending can be in the thousands while orders are in "
        "single digits, and without this step spending would dominate). This rescaling is called "
        "<b>feature scaling</b>."]))
    s.append(P("<b>How many groups?</b> The algorithm needs to be told <i>k</i>. Rather than guess, the project "
               "tried every value from 3 to 8 and measured how cleanly separated the groups were, using the "
               "<b>silhouette score</b> (from −1 to 1; higher means each customer sits clearly inside its own "
               "group). Four groups scored best. Two groups would have scored higher still, but two groups are "
               "too crude to plan marketing around, so the range started at three."))
    s.append(fig("k_choice", "Silhouette score for each number of groups. Four groups gave the cleanest split.",
                 width=CW * 0.55))
    s.append(fig("segments", "Left: every customer by recency and spend, coloured by group. Right: each group's "
                             "share of customers (grey) and of revenue (colour)."))
    s.append(table([
        ["Group", "Customers", "Share of revenue", "Typical customer", "Suggested action"],
        ["Champions", "1,198 (20%)", "74%", "13 orders, £4,836 spent, last order 17 days ago",
         "Reward and retain: early access, loyalty tier, referrals"],
        ["At Risk", "1,444 (25%)", "16%", "4 orders, £1,441 spent, but silent for 185 days",
         "Win-back campaign now"],
        ["New / Promising", "1,251 (21%)", "6%", "3 orders, £708, last order 25 days ago",
         "Welcome journey and a second-purchase incentive"],
        ["Needs Attention", "1,952 (33%)", "4%", "1 order, £272, over a year ago",
         "Low-cost reactivation offer"],
    ], [CW * 0.17, CW * 0.14, CW * 0.13, CW * 0.29, CW * 0.27]))
    s.append(box("result", "", [
        "The At Risk group used to spend about <b>£1.9M a year</b>. Winning back even 5% of that is worth about "
        "£97k a year. The dashboard's campaign planner lets a manager type in a response rate, a cost per "
        "contact and a profit margin, and shows whether a campaign would pay for itself."]))
    s.append(box("plain", "", "Like sorting a class into reading groups by watching how they read, rather than "
                              "by their surname. The computer suggests the groups; people name them and decide "
                              "what to do with each."))

    # ---------------- 7. forecasting
    s += section(7, "Step 4 – Forecasting: what will sell next, and how sure are we?",
                 "A forecast is an educated estimate of the future based on the past. Here, the task is to "
                 "predict how many units of each of the 50 biggest products will sell in each of the next four "
                 "weeks.")
    s.append(P("<b>Why weekly, and why only 50 products?</b> Daily sales of a single product in a wholesaler are "
               "mostly zeros with the occasional big order, which is close to impossible to predict. Adding them "
               "up by week makes the pattern visible. The 50 products chosen are the A-class best sellers that "
               "matter most for stock (Part 5)."))
    s.append(fig("forecast_example", "The best-selling product. Black: what actually sold each week. Blue: what "
                                     "the model predicted one week earlier, during weeks it had never seen. "
                                     "Shaded bands: the likely range (80% and 95%). Dots: the forecast for the "
                                     "next four weeks. The ranges are wide because a single "
                                     "wholesale order can be hundreds of units."))
    s.append(P("<b>Eight methods were compared</b>, from the very simple to the sophisticated:"))
    s.append(table([
        ["Method", "How it works, in one sentence", "Type"],
        ["Naive", "Next week will be the same as last week.", "baseline"],
        ["12-week average", "Next week will be the average of the last twelve weeks.", "baseline"],
        ["Same week last year", "Next week will be what sold in the same week a year ago.", "baseline"],
        ["ETS (exponential smoothing)", "A weighted average where recent weeks count more, plus a gently fading "
                                        "trend.", "statistical"],
        ["Ridge regression", "Draws the best straight-line relationship between past patterns and next week's "
                             "sales, held back from over-reacting.", "machine learning"],
        ["Random forest", "Hundreds of simple decision trees each make a guess; the forest averages them.",
         "machine learning"],
        ["XGBoost (two versions)", "Builds trees one after another, each correcting the mistakes of the last. "
                                   "One version sees only sales history, the other also sees prices and the "
                                   "calendar.", "machine learning"],
    ], [CW * 0.27, CW * 0.55, CW * 0.18]))
    s.append(box("concept", "Baselines", [
        "A <b>baseline</b> is a deliberately simple method that any clever model must beat to be worth its "
        "complexity. Without a baseline, an error of 50% sounds terrible – but if the simple average is wrong by "
        "53%, 50% is an improvement. Baselines keep the analysis honest."]))
    s.append(box("concept", "Supervised learning and features", [
        "The machine-learning models learn from examples where the answer is known: \"given what we knew at "
        "this point, here is what actually sold four weeks later\". This is <b>supervised learning</b>. The "
        "information given to the model is called its <b>features</b>: sales in each of the last 1–12 weeks, "
        "recent averages and volatility, sales in the same week last year, how many recent weeks had no sales, "
        "the price compared with usual, and calendar facts such as weeks until Christmas.",
        "Each product's numbers are divided by its own typical level, so a model can learn one shared pattern "
        "(\"sales double before Christmas\") that applies to a product selling 50 a week and one selling 5,000. "
        "The numbers are also compressed with a logarithm so that a single huge order does not dominate what "
        "the model learns."]))
    s.append(P("<b>The most important rule: no peeking at the future.</b> If a model is accidentally given "
               "information it would not have had at the time, it will look brilliant in testing and fail in "
               "real life. This mistake is called <b>data leakage</b>, and the project is built to prevent it."))
    s.append(fig("backtest", "Walk-forward testing. In each round the model learns only from the weeks before a "
                             "cut-off (blue) and is scored on the weeks after it (orange). Then the cut-off moves "
                             "forward and it happens again."))
    s.append(box("concept", "Training, testing and walk-forward backtesting", [
        "Models are judged on data they did not learn from – the <b>test set</b> – because the goal is to "
        "predict the unknown future, not to memorise the past. For time-based data the test must also respect "
        "time order: you cannot train on 2011 and test on 2010.",
        "This project uses a <b>walk-forward backtest</b> over the last 26 weeks: stand at a point in the past, "
        "forecast the next four weeks using only what was known then, compare with what really happened, step "
        "forward a week and repeat. The machine-learning models are re-trained every four weeks on the newly "
        "available data, as they would be in real use. Choices about how to prepare the data were made on an "
        "earlier period, never on the test weeks, so the test stays a fair exam."]))
    s.append(box("concept", "Overfitting", [
        "A model <b>overfits</b> when it learns the quirks and noise of its training data instead of the real "
        "pattern – like a student who memorises past exam answers instead of understanding the subject. "
        "Testing on unseen weeks is how overfitting is caught."]))
    s.append(P("<b>How accuracy was measured.</b> The main score is <b>WAPE</b> (weighted absolute percentage "
               "error): add up how far off every forecast was, in units, and divide by the total units actually "
               "sold. A WAPE of 50% means that across all products and weeks, the forecasts were off by an "
               "amount equal to half of what sold. That sounds large, but weekly sales of individual wholesale "
               "products are very lumpy, and what matters is the comparison between methods."))
    s.append(fig("models", "Forecast error for each method on the 26 test weeks (lower is better). Blue: best. "
                           "Orange: the 12-week average baseline.", width=CW * 0.86))
    s.append(box("concept", "Statistical significance", [
        "Is a 4.8% improvement real, or just luck in which weeks were tested? A <b>statistical test</b> answers "
        "this. The project uses the <b>Diebold–Mariano test</b>, designed for comparing forecasts. It returns a "
        "<b>p-value</b>: roughly, the chance of seeing a difference this large if the two methods were really "
        "equally good. ETS scored p = 0.016 against the 12-week average – below the usual 0.05 threshold, so "
        "the improvement is treated as real. None of the machine-learning models passed that test."]))
    s.append(box("result", "Simple beat complex – and that is a finding, not a failure", [
        "ETS, a well-established statistical method, was the most accurate (WAPE 50.3% versus 52.8% for the "
        "12-week average). The machine-learning models came close but were not reliably better than the simple "
        "average. With only about two years of weekly history per product there is not much for a complex "
        "model to learn from. Reporting this honestly, instead of presenting the fanciest model as the winner, "
        "is part of good practice."]))
    s.append(P("<b>How sure are we? Prediction intervals.</b> A single number (\"275 units\") hides how uncertain "
               "it is. So every forecast also comes with a range: an <b>80% interval</b> that should contain the "
               "real figure four times out of five, and a wider <b>95% interval</b>."))
    s.append(box("concept", "Prediction intervals from past errors", [
        "The ranges are built from the model's own track record. During the backtest we know exactly how wrong "
        "each forecast was. Those errors are collected (scaled to each product's typical week, and kept "
        "separately for 1, 2, 3 and 4 weeks ahead), and the range is set so that it would have covered 80% or "
        "95% of them. This approach is related to <b>conformal prediction</b>.",
        "To check the ranges honestly, they were built from the first half of the test weeks and checked on "
        "the second half. The 80% range caught the real figure 73% of the time and the 95% range 91% of the "
        "time – a little short, because the checking half contained the Christmas rush, which the first half "
        "had never seen. The dashboard states this rather than hiding it."]))

    # ---------------- 8. inventory
    s += section(8, "Step 5 – Stock decisions: turning forecasts into orders",
                 "A forecast does not tell you how many boxes to order. This step turns forecasts into an "
                 "ordering rule and then tests that rule against what really happened.")
    s.append(fig("sawtooth", "How a periodic re-ordering policy behaves (an illustration, not real data). Stock "
                             "falls as items sell; every review the shop orders enough to get back up to a "
                             "target level.", width=CW * 0.86))
    s.append(P("<b>The ordering rule.</b> Every week (the review period) the shop checks its stock and orders "
               "enough to reach an <b>order-up-to level</b>. That level is the forecast demand until the next "
               "delivery can arrive (one week of lead time plus one week until the next review), plus a "
               "<b>safety stock</b> to cover forecasts that turn out too low."))
    s.append(box("concept", "Safety stock and service level", [
        "<b>Safety stock</b> is a buffer for surprises. Its size depends on how wrong the forecasts usually are "
        "and on the <b>service level</b> the shop wants – here 95%, meaning stock should be enough in about 19 "
        "weeks out of 20. A method that forecasts more accurately needs a smaller buffer, so better forecasts "
        "can mean less money tied up in stock. Each method's buffer is calculated from its own past errors."]))
    s.append(P("<b>Testing it: simulation.</b> The project replays the 26 test weeks for every product. Each "
               "method starts with the same stock and faces the same real customer demand. Whatever is not in "
               "stock is a lost sale. Two costs are counted: <b>holding cost</b> (money tied up and storage, "
               "about 0.5% of the item's price per week) and <b>lost margin</b> (the profit lost on every unit a "
               "customer wanted but could not get, assumed to be 40% of the price). Real-world rules are "
               "included too: a minimum order of 12 units and a storage limit of 10 weeks of average demand."))
    s.append(box("concept", "Simulation", [
        "A <b>simulation</b> is a controlled replay of a process using a model of how it works. Instead of "
        "experimenting with real stock and real customers, you can try many policies safely on the computer and "
        "compare the results. The \"perfect foresight\" line shows what would happen if the future were known "
        "exactly – impossible in practice, but it shows how much room for improvement is left."]))
    s.append(fig("inventory_cost", "Total stock cost over the 26 weeks for each forecasting method, split into "
                                   "holding cost (blue) and profit lost to empty shelves (orange), with the share "
                                   "of customer demand that was served.", width=CW * 0.92))
    s.append(box("result", "Accuracy and cost are not the same thing", [
        "The cheapest policy used the <b>naive</b> forecast (\"same as last week\"): £47k in total against £59k "
        "for the 12-week average, a 20% saving, while serving 90% of demand instead of 86%. It is not more "
        "accurate. Its advantage is that it forecasts too low less often than the others, so it keeps more "
        "stock (65% more on average) and loses fewer sales. With an empty shelf costing about 80 times more per "
        "week than a spare unit, erring on the high side pays.",
        "The lesson is general: <b>always judge a model by the decision it supports, not only by its accuracy "
        "score.</b>"]))
    s.append(box("concept", "Risk matrix", [
        "The dashboard also places every product on a <b>risk matrix</b>: how much money is at stake over the "
        "next four weeks (forecast units × price) against how wrong forecasts for that product have been. That "
        "splits products into four zones – Critical (valuable and unpredictable: keep extra buffer and review "
        "weekly), Core (valuable and predictable: keep lean and automate), Volatile (cheap but unpredictable: "
        "order small and often) and Routine (auto-replenish)."]))

    # ---------------- 9. basket
    s += section(9, "Step 6 – Bought together: hidden bundles in the baskets",
                 "Some products are bought together far more often than chance would explain. Finding these "
                 "pairs is called market-basket analysis.")
    s.append(P("Each order is treated as a basket of products. For the 500 most frequently ordered products, the "
               "project counted how often every pair appears in the same order, and kept pairs seen in at least "
               "20 orders. Three numbers describe each pair:"))
    s.append(table([
        ["Measure", "Question it answers", "Example: dog mug → cat mug"],
        ["Support", "How common is the pair overall?", "1.0% of all orders contain both mugs (395 orders)."],
        ["Confidence", "If a customer buys the first item, how often do they also buy the second?",
         "75% of orders with the dog-and-ball mug also include the cat-and-bird mug."],
        ["Lift", "How much more often than pure chance?",
         "46 times more often than if the two mugs were bought independently."],
    ], [CW * 0.16, CW * 0.40, CW * 0.44]))
    s.append(box("concept", "Association rules – and correlation is not causation", [
        "Pairs like these are called <b>association rules</b>. They describe what happens together, not why. A "
        "high lift does not prove that one product causes the purchase of the other – both might be bought "
        "because they are on the same catalogue page. The rules suggest ideas (a bundle, a \"customers also "
        "bought\" box); a real test with customers would confirm them."]))
    s.append(box("result", "", "The strongest pairs are matching designs from the same range – the two coffee "
                               "mugs, rooms of the same doll's house – and the most frequent pair is two colours "
                               "of the same jumbo bag (1,426 orders). Natural bundles hiding in plain sight."))

    # ---------------- 10. insights
    s += section(10, "Insights written in plain English",
                 "Charts need interpreting. The Insights Lab page turns the analysis into short written findings, "
                 "ranked by how notable they are.")
    s.append(P("<b>How it works.</b> A set of small analyses runs on the data: year-on-year growth, seasonality, "
               "revenue at risk, the value of the Champions, best bundle, product concentration, export growth, "
               "returns, forecasting and stock results. Each fills a sentence template with the numbers it "
               "computed, for example: \"Nov sells 1.82x an average month and Feb only 0.66x.\""))
    s.append(box("concept", "Templates, not guesswork", [
        "This is <b>template-based natural-language generation</b>. Every number in every sentence comes "
        "directly from the data, so nothing can be invented. If the data cannot support a finding – for "
        "example, if there are not two comparable years – that finding is skipped instead of being forced. "
        "Year-on-year comparisons only use months that are complete in both years, so a half-finished December "
        "never looks like a collapse."]))
    s.append(table([
        ["Finding", "Headline"],
        ["1.82x", "November is peak season"],
        ["£1.9M", "A year of revenue is drifting away with the At Risk customers"],
        ["74%", "20% of customers bring 74% of revenue"],
        ["−20%", "The naive stock policy costs 20% less than the 12-week average"],
        ["46x", "A natural bundle hides in the baskets (the two coffee mugs)"],
        ["+2.5%", "Revenue grew 2.5% year on year"],
        ["22%", "22% of products make 80% of revenue"],
        ["3.8%", "Returns reverse 3.8% of product sales"],
        ["+£105k", "Australia is the fastest-growing export market"],
    ], [CW * 0.18, CW * 0.82]))

    # ---------------- 11. dashboard
    s += section(11, "The dashboard: putting it in people's hands",
                 "Analysis that lives in a notebook helps nobody. The results are presented in an interactive "
                 "website – a dashboard – that a manager can open in a browser.")
    s.append(fig("shot_overview_light", "The Overview page in light mode: animated headline numbers, the sales "
                                        "trend, business health checks, a world map, top findings and suggested "
                                        "actions.", ext="jpg", border=True))
    s.append(table([
        ["Page", "What it answers"],
        ["Overview", "Revenue, orders, growth and business health at a glance, for a period you choose."],
        ["Sales", "Trends by month and category, a product heatmap, a clickable world map, and products bought "
                  "together."],
        ["Forecasting", "Pick a product and a method: past accuracy, the next four weeks and the likely range."],
        ["Customers", "The four groups. Click one and the whole page focuses on it; draw a loop around customers "
                      "to study and export them; plan a campaign."],
        ["Inventory", "Compare ordering policies, change the assumptions and re-run the simulation, see the risk "
                      "matrix and download an order plan."],
        ["Insights Lab", "The written findings from Part 10, filterable by topic."],
        ["Model Performance", "The forecasting contest in detail: every method, every error measure, the "
                              "significance tests and the data quality checks."],
        ["Explorer", "The full story of any single product or customer, with shareable links."],
    ], [CW * 0.22, CW * 0.78]))
    s.append(fig("shot_customers", "The Customers page after clicking the At Risk group: the scatter plot "
                                   "filters to that group and a spotlight panel appears below.", ext="jpg",
                 border=True))
    s.append(fig("shot_forecasting", "The Forecasting page: past forecasts against real sales, the next four "
                                     "weeks, and the 80% and 95% ranges.", ext="jpg", border=True))
    s.append(P("<b>Design choices, and why.</b>"))
    s += bullets([
        "<b>Colours have meaning.</b> Every product category, customer group and model keeps the same colour on "
        "every page. The colour palettes were checked with a validation tool for colour-blind safety and "
        "contrast, separately for light and dark mode.",
        "<b>Light and dark themes.</b> The dashboard follows the reader's system setting, and a button in every "
        "page header switches all controls, charts and cards together.",
        "<b>Works on a phone.</b> Cards reflow, columns stack and controls wrap on small screens.",
        "<b>No made-up \"live\" data.</b> The counting-up numbers are the real totals. Three-dimensional charts "
        "were avoided because perspective distorts comparisons.",
        "<b>Honesty on screen.</b> Where a result is uncertain or below target (such as interval coverage), the "
        "page says so."])
    ph = CW * 0.66 * 500 / 800
    pair = Table([[Image(str(IMG / "shot_overview_dark.jpg"), width=CW * 0.66, height=ph),
                   Image(str(IMG / "shot_mobile.jpg"), width=ph * 750 / 1624, height=ph)]],
                 colWidths=[CW * 0.70, CW * 0.30])
    pair.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                              ("ALIGN", (1, 0), (1, 0), "CENTER")]))
    s.append(KeepTogether([pair, Paragraph("The same Overview in dark mode, and the light-mode layout on a phone.",
                                           ST["cap"])]))

    # ---------------- 12. engineering
    s += section(12, "Behind the scenes: making it reliable and repeatable",
                 "A good analysis can be re-run by someone else and give the same answer. Much of the work went "
                 "into making that true.")
    s.append(table([
        ["Practice", "What it means here", "Why it matters"],
        ["One-command pipeline", "A single command runs every step, from raw file to dashboard data.",
         "Nothing depends on someone remembering to click things in the right order."],
        ["Configuration file", "Every setting – cleaning thresholds, models, stock costs, random seed – lives in "
                               "one file.", "Assumptions are visible and easy to change, never buried in code."],
        ["Automated tests", "29 tests check cleaning rules, that forecasts never use future data, error "
                            "formulas, simulation rules, basket counts, interval coverage and the insight "
                            "logic.", "Mistakes are caught automatically every time the code changes."],
        ["Model registry", "Each run saves its models with fingerprints of the code, settings and data.",
         "Any result can be traced back to exactly what produced it."],
        ["SQL database", "Clean data is also stored in a small database, with ready-made queries.",
         "Analysts can ask their own questions in a standard language."],
        ["Docker container", "The whole app is packaged with everything it needs into one 1.65 GB image.",
         "It runs the same on any computer, with one command."],
    ], [CW * 0.2, CW * 0.44, CW * 0.36]))
    s.append(box("concept", "Reproducibility", [
        "<b>Reproducibility</b> means someone else can repeat your work and get the same results. It needs the "
        "same data, the same code, the same settings and, for anything involving randomness, the same random "
        "<b>seed</b> (the starting number for the random choices, such as k-means' starting points)."]))
    s.append(box("plain", "What is a container?", "Think of a shipping container: whatever is inside – here, the "
                                                   "program, its libraries and the processed data – travels as "
                                                   "one sealed box and works the same way on whichever ship "
                                                   "(computer) carries it."))
    s.append(P("<b>Tools used.</b> Python as the programming language; pandas for tables; scikit-learn, "
               "statsmodels and XGBoost for the models; SQLite for the database; Streamlit and Plotly for the "
               "interactive dashboard; matplotlib and ReportLab for this document; Docker for packaging."))

    # ---------------- 13. limitations
    s += section(13, "Honest limitations",
                 "Every analysis rests on assumptions. Knowing them is as important as knowing the results.")
    s += bullets([
        "<b>One business, one period.</b> The data covers one UK wholesaler from 2009 to 2011. Patterns may "
        "differ for other shops or today.",
        "<b>Costs are assumed.</b> The data has no profit margins or storage costs, so the stock simulation uses "
        "stated assumptions (40% margin, 0.5% of price per week to hold stock). Different numbers could change "
        "which policy is cheapest; the dashboard lets you change them.",
        "<b>No real stock levels.</b> The order plan assumes current stock equals one week of recent demand. A "
        "real stock feed would replace this.",
        "<b>Guests are invisible to segmentation.</b> Purchases without a customer number (13.5% of revenue) are "
        "counted in sales and forecasts but cannot be grouped by customer.",
        "<b>Only the top 50 products are forecast.</b> The long tail would need simpler methods.",
        "<b>Ranges are slightly too narrow.</b> The 80% range covered 73% in testing; the Christmas peak was the "
        "main reason.",
        "<b>Patterns are not causes.</b> Bundles and growth figures describe what happened together, not why."])
    s.append(box("plain", "", "A good analyst tells you where the numbers are strong and where they are "
                              "assumptions. That is what this list is for."))

    # ---------------- 14. glossary
    s += section(14, "Glossary", "The terms used in this guide, in alphabetical order.")
    gl = [
        ("ABC analysis", "Sorting products into A, B and C classes by their share of revenue."),
        ("Algorithm", "A precise set of steps a computer follows to solve a problem."),
        ("Association rule", "A pattern of the form \"orders with X also tend to contain Y\"."),
        ("Backtest", "Testing a forecasting method on past periods as if they were the future."),
        ("Baseline", "A deliberately simple method that a more complex model must beat."),
        ("Clustering", "Grouping similar items together without being told the groups in advance."),
        ("Confidence (rule)", "How often the second item appears when the first one does."),
        ("Data leakage", "Accidentally letting a model use information it would not have had at the time."),
        ("Dataset", "A collection of data, usually a table of rows and columns."),
        ("ETS", "Exponential smoothing: a forecast that weights recent weeks more, with an optional trend."),
        ("Exploratory data analysis", "Looking at data from many angles to find patterns before modelling."),
        ("Feature", "A piece of information given to a model to make a prediction."),
        ("Feature scaling", "Putting numbers on comparable scales so none dominates just because it is bigger."),
        ("Fill rate", "The share of customer demand that was served from stock."),
        ("k-means", "A clustering algorithm that finds k groups around k centre points."),
        ("Lift", "How many times more often two items appear together than chance would predict."),
        ("Machine learning", "Methods that learn patterns from examples instead of following hand-written rules."),
        ("Outlier", "A value far away from the rest of the data."),
        ("Overfitting", "Learning the noise in training data so well that the model fails on new data."),
        ("p-value", "Roughly, how likely a result this strong would be by pure chance."),
        ("Pareto principle", "The \"80/20 rule\": a small share of causes produces most of the effect."),
        ("Pipeline", "A fixed sequence of steps that turns raw data into results."),
        ("Prediction interval", "A range that should contain the real value a stated share of the time."),
        ("Reproducibility", "Being able to repeat an analysis and get the same results."),
        ("RFM", "Recency, Frequency, Monetary value: three numbers describing a customer's buying."),
        ("Safety stock", "Extra stock held as a buffer against forecasts that turn out too low."),
        ("Seasonality", "A pattern that repeats with the calendar, such as a Christmas peak."),
        ("Service level", "The target chance of having enough stock in a given period."),
        ("Silhouette score", "A measure from −1 to 1 of how cleanly items sit inside their own cluster."),
        ("Simulation", "A computer replay of a process used to compare decisions safely."),
        ("Statistical significance", "Evidence that a difference is unlikely to be due to chance alone."),
        ("Supervised learning", "Learning from examples where the correct answer is known."),
        ("Support (rule)", "The share of all orders that contain a given pair of items."),
        ("Test set", "Data held back from training and used only to judge a model."),
        ("Unsupervised learning", "Finding structure in data without known answers, such as clustering."),
        ("Validation", "Automatic checks that data or results meet stated rules."),
        ("WAPE", "Weighted absolute percentage error: total forecast error divided by total actual sales."),
    ]
    s.append(table([["Term", "Meaning"]] + [[a, b] for a, b in gl], [CW * 0.28, CW * 0.72], keep=False))
    return s


def main():
    doc = BaseDocTemplate(str(OUT), pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN, topMargin=20 * mm,
                          bottomMargin=18 * mm, title="Retail Intelligence, explained",
                          author="Retail Intelligence project", subject="A plain-English guide")
    frame = Frame(MARGIN, 18 * mm, CW, H - 38 * mm, id="f", leftPadding=0, rightPadding=0, topPadding=0,
                  bottomPadding=0)
    doc.addPageTemplates([PageTemplate("cover", [frame], onPage=cover_page),
                          PageTemplate("normal", [frame], onPage=normal_page)])
    doc.build(build())
    print("wrote", OUT)


if __name__ == "__main__":
    main()
