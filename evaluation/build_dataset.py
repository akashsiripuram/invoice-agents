"""Build the evaluation dataset: invoices plus their correct answers.

Each case below is written once as data (the "ground truth"). This script
renders it into an invoice file in one of six layouts, as plain text, an
image (PNG) or a scanned-style PDF, and saves the correct answer to
dataset/truth.json. Because file and answer come from the same data, the
answer is always exactly what is printed.

Run it again after changing the cases:
    python evaluation/build_dataset.py
"""

import json
import sys
from datetime import date
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agents.validator import gstin_checksum  # noqa: E402

DATASET_DIR = Path(__file__).resolve().parent / "dataset"
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def gstin(state: str, pan: str, valid: bool = True) -> str:
    """Build a GSTIN with a correct check digit (or a wrong one if valid=False)."""
    first14 = f"{state}{pan}1Z"
    check = gstin_checksum(first14)
    if not valid:
        check = "A" if check != "A" else "B"
    return first14 + check


def inr(x: float) -> str:
    """Indian digit grouping: 1234567.5 -> 12,34,567.50"""
    sign = "-" if x < 0 else ""
    whole, frac = f"{abs(x):.2f}".split(".")
    if len(whole) > 3:
        head, tail = whole[:-3], whole[-3:]
        groups = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        if head:
            groups.insert(0, head)
        whole = ",".join(groups + [tail])
    return f"{sign}{whole}.{frac}"


def usd(x: float) -> str:
    return f"{x:,.2f}"


def d(iso: str) -> date:
    return date.fromisoformat(iso)


def ordinal(n: int) -> str:
    suffix = "th" if 11 <= n % 100 <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


# ---------------------------------------------------------------------------
# The cases. Numbers are what the invoice PRINTS (errors included on purpose).
# ---------------------------------------------------------------------------

BRIGHTLEAF = ("BrightLeaf Office Supplies Pvt Ltd", gstin("36", "AABCB1234F"))
CLOUDNEST = ("CloudNest Software Solutions", gstin("29", "AAGCC5678K"))
SHAKTI = ("Shakti Electricals & Hardware", gstin("27", "AAFCS4321M"))
ANNAPURNA = ("Annapurna Caterers", None)
METRO = ("Metro Logistics Pvt Ltd", gstin("07", "AACCM9876Q"))
SUNRISE = ("Sunrise Printing Press", gstin("33", "AAPFS2468H"))
GREENFIELD = ("Greenfield Facility Services LLP", gstin("24", "AAJFG1357L"))
FIZZ = ("FizzUp Beverages Pvt Ltd", gstin("29", "AADCF8642N"))

CASES = [
    dict(id="01_gst_clean", layout="gst_table", fmt="txt", vendor=BRIGHTLEAF, number="BL-2026-0611",
         date="2026-11-10", due="2026-12-10",
         items=[("A4 Paper Ream (500 sheets)", 20, 280), ("Whiteboard Markers (pack of 10)", 5, 350),
                ("Box Files", 12, 95)],
         tax=("cgst_sgst", 18), codes=[]),
    dict(id="02_gst_line_error", layout="gst_table", fmt="txt", vendor=BRIGHTLEAF, number="BL-2026-0640",
         date="2026-11-21", due="2026-12-21",
         items=[("Printer Toner Cartridge", 3, 2450, 7650), ("Stapler Pins (box)", 10, 40)],
         tax=("cgst_sgst", 18), codes=["LINE_MATH"]),
    dict(id="03_igst_clean", layout="igst_simple", fmt="txt", vendor=CLOUDNEST, number="CN/INV/2026/912",
         date="2026-11-03", due="2026-11-18",
         items=[("Team Plan - Monthly Subscription", 15, 1200), ("Priority Support Add-on", 1, 3000)],
         tax=("igst", 18), codes=[]),
    dict(id="04_igst_total_error", layout="igst_simple", fmt="txt", vendor=METRO, number="ML/2026/7781",
         date="2026-10-28", due="2026-11-27",
         items=[("Freight Hyderabad to Delhi (2 tonnes)", 1, 18500), ("Loading & Unloading", 1, 1500)],
         tax=("igst", 12), total=23600, codes=["TOTAL_MISMATCH"]),
    dict(id="05_messy_clean", layout="messy_bill", fmt="txt", vendor=ANNAPURNA, number="214",
         date="2026-12-02", due=None,
         items=[("veg thali", 30, 150), ("butter milk", 30, 20), ("gulab jamun", 30, 25)],
         tax=None, codes=[]),
    dict(id="06_messy_line_error", layout="messy_bill", fmt="txt", vendor=ANNAPURNA, number="219",
         date="2026-12-09", due=None,
         items=[("tea", 40, 15), ("samosa", 40, 18, 760), ("biscuits pack", 10, 30)],
         tax=None, codes=["LINE_MATH"]),
    dict(id="07_us_style", layout="us_style", fmt="txt", vendor=("Pixel Forge Design Studio LLC", None),
         email="accounts@pixelforge.example", number="PF-10482", date="2026-11-05", due="2026-12-05",
         currency="USD", items=[("Logo redesign", 1, 1800), ("Brand guideline document", 1, 950),
                                ("Social media templates", 12, 45)],
         tax=("sales_tax", 8.25), codes=["TAX_WITHOUT_GSTIN", "UNUSUAL_TAX_RATE"]),
    dict(id="08_compact_large", layout="compact_line", fmt="txt", vendor=SHAKTI, number="SEH/1123",
         date="2026-11-14", due="2026-12-14",
         items=[("Copper Cable 4 sq mm (90 m roll)", 25, 3850), ("MCB 32A Double Pole", 40, 640),
                ("Distribution Board 12-way", 6, 4200)],
         tax=("cgst_sgst", 18), codes=[]),
    dict(id="09_compact_bad_gstin", layout="compact_line", fmt="txt",
         vendor=("Shakti Electricals & Hardware", gstin("27", "AAFCS4321M", valid=False)), number="SEH/1131",
         date="2026-11-20", due="2026-12-20",
         items=[("LED Panel Light 18W", 30, 420), ("Wall Switch 6A", 60, 35)],
         tax=("cgst_sgst", 18), codes=["GSTIN_CHECKSUM"]),
    dict(id="10_footer_spaced_gstin", layout="email_footer", fmt="txt", vendor=SUNRISE,
         email="billing@sunriseprint.example", number="SPP-2026-338", date="2026-11-08", due="2026-11-23",
         items=[("Visiting Cards (box of 100)", 25, 180), ("Letterheads A4 (ream)", 4, 900)],
         tax=("cgst_sgst", 5), codes=[]),
    dict(id="11_footer_no_gstin", layout="email_footer", fmt="txt", vendor=("Quick Fix Repairs", None),
         email="quickfix.repairs@mail.example", number="QF-88", date="2026-11-25", due="2026-12-05",
         items=[("AC servicing (split unit)", 4, 750), ("Gas refill", 1, 2500)],
         tax=("cgst_sgst", 18), codes=["TAX_WITHOUT_GSTIN"]),
    dict(id="12_gst_discount", layout="gst_table", fmt="txt", vendor=CLOUDNEST, number="CN/INV/2026/955",
         date="2026-11-30", due="2026-12-15",
         items=[("Annual Storage Plan 1 TB", 2, 9000), ("Loyalty Discount", 1, -1500)],
         tax=("cgst_sgst", 18), codes=["NEGATIVE_AMOUNT"]),
    dict(id="13_igst_legacy_no_due", layout="igst_simple", fmt="txt", vendor=METRO, number="ML/2026/7802",
         date="2026-11-12", due=None,
         items=[("Warehouse storage (pallet-month)", 18, 650)],
         tax=("igst", 12), codes=[]),
    dict(id="14_gst_due_before", layout="gst_table", fmt="txt", vendor=GREENFIELD, number="GFS/26/1407",
         date="2026-12-01", due="2026-11-15",
         items=[("Housekeeping services - November", 1, 42000), ("Pest control", 1, 3500)],
         tax=("cgst_sgst", 18), codes=["DUE_BEFORE_INVOICE"]),
    dict(id="15_messy_many_items", layout="messy_bill", fmt="txt", vendor=("Lakshmi Stationery Mart", None),
         number="1093", date="2026-11-18", due=None,
         items=[("long notebook", 24, 45), ("gel pen blue", 50, 10), ("pencil box", 12, 60),
                ("eraser", 30, 5), ("sharpener", 30, 7), ("chart paper", 20, 12)],
         tax=None, codes=[]),
    dict(id="16_compact_subtotal_error", layout="compact_line", fmt="txt", vendor=SUNRISE, number="SPP-2026-351",
         date="2026-11-27", due="2026-12-12",
         items=[("Flex Banner 6x3 ft", 8, 540), ("Standee with print", 3, 1650)],
         tax=("cgst_sgst", 18), subtotal=9500, codes=["SUBTOTAL_MISMATCH"]),
    dict(id="17_footer_28pct", layout="email_footer", fmt="txt", vendor=SHAKTI,
         email="sales@shaktielectricals.example", number="SEH/1140", date="2026-10-30", due="2026-11-29",
         items=[("Split AC 1.5 Ton (installation incl.)", 2, 38500)],
         tax=("cgst_sgst", 28), codes=[]),
    dict(id="18_gst_40pct", layout="gst_table", fmt="txt", vendor=FIZZ, number="FZ-26-5521",
         date="2026-12-04", due="2026-12-19",
         items=[("Aerated drink 300 ml (crate of 24)", 15, 480)],
         tax=("cgst_sgst", 40), codes=[]),
    dict(id="19_png_gst_clean", layout="gst_table", fmt="png", vendor=GREENFIELD, number="GFS/26/1388",
         date="2026-11-02", due="2026-11-17",
         items=[("Security services - October", 1, 56000), ("Garden maintenance", 1, 6500)],
         tax=("cgst_sgst", 18), codes=[]),
    dict(id="20_png_messy_error", layout="messy_bill", fmt="png", vendor=ANNAPURNA, number="226",
         date="2026-12-11", due=None,
         items=[("veg biryani", 25, 160, 4200), ("raita", 25, 20)],
         tax=None, codes=["LINE_MATH"]),
    dict(id="21_png_igst_clean", layout="igst_simple", fmt="png", vendor=FIZZ, number="FZ-26-5490",
         date="2026-11-24", due="2026-12-09",
         items=[("Mineral water 1 L (case of 12)", 40, 180), ("Fruit juice 200 ml (case of 30)", 10, 600)],
         tax=("igst", 5), codes=[]),
    dict(id="22_pdf_compact_clean", layout="compact_line", fmt="pdf", vendor=BRIGHTLEAF, number="BL-2026-0655",
         date="2026-11-28", due="2026-12-28",
         items=[("Ergonomic Office Chair", 6, 7400), ("Desk Lamp LED", 6, 1150)],
         tax=("cgst_sgst", 18), codes=[]),
    dict(id="23_pdf_footer_total_error", layout="email_footer", fmt="pdf", vendor=CLOUDNEST,
         email="billing@cloudnest.example", number="CN/INV/2026/961", date="2026-12-05", due="2026-12-20",
         items=[("API usage overage (10k calls)", 7, 800)],
         tax=("cgst_sgst", 18), total=6908, codes=["TOTAL_MISMATCH"]),
    dict(id="24_pdf_round_off", layout="gst_table", fmt="pdf", vendor=SUNRISE, number="SPP-2026-360",
         date="2026-12-03", due="2026-12-18",
         items=[("Brochure printing (tri-fold)", 333, 3.5)],
         tax=("cgst_sgst", 18), round_off=True, codes=[]),
]


# ---------------------------------------------------------------------------
# Work out the printed numbers for each case
# ---------------------------------------------------------------------------


def compute(case: dict) -> dict:
    """Return the expected Invoice (as a dict) for a case."""
    items = []
    for it in case["items"]:
        desc, qty, price = it[0], it[1], it[2]
        amount = it[3] if len(it) > 3 else round(qty * price, 2)
        items.append({"description": desc, "quantity": qty, "unit_price": price, "amount": amount})

    subtotal = case.get("subtotal", round(sum(i["amount"] for i in items), 2))
    tax_kind = case["tax"]
    parts = []  # (label, amount) printed tax lines
    if tax_kind is None:
        tax = 0.0
    elif tax_kind[0] == "cgst_sgst":
        half = round(subtotal * tax_kind[1] / 200, 2)
        parts = [(f"CGST @ {tax_kind[1] / 2:g}%", half), (f"SGST @ {tax_kind[1] / 2:g}%", half)]
        tax = round(2 * half, 2)
    elif tax_kind[0] == "igst":
        tax = round(subtotal * tax_kind[1] / 100, 2)
        parts = [(f"IGST @ {tax_kind[1]:g}%", tax)]
    else:  # sales tax
        tax = round(subtotal * tax_kind[1] / 100, 2)
        parts = [(f"Sales Tax ({tax_kind[1]:g}%)", tax)]

    round_off = 0.0
    total = round(subtotal + tax, 2)
    if case.get("round_off"):
        rounded = float(round(total))
        round_off = round(rounded - total, 2)
        total = rounded
    total = case.get("total", total)

    name, gst = case["vendor"]
    return {
        "expected": {
            "vendor_name": name,
            "vendor_gstin": gst,
            "vendor_email": case.get("email"),
            "invoice_number": case["number"],
            "invoice_date": case["date"],
            "due_date": case["due"],
            "currency": case.get("currency", "INR"),
            "line_items": items,
            "subtotal": subtotal,
            "tax_amount": tax,
            "total": total,
        },
        "tax_parts": parts,
        "round_off": round_off,
    }


# ---------------------------------------------------------------------------
# Six layouts
# ---------------------------------------------------------------------------


def layout_gst_table(e, parts, round_off):
    dt, due = d(e["invoice_date"]), e["due_date"] and d(e["due_date"])
    lines = [
        "                           TAX INVOICE",
        e["vendor_name"],
        f"GSTIN: {e['vendor_gstin']}" if e["vendor_gstin"] else "",
        "",
        f"Invoice No: {e['invoice_number']:<22} Date: {dt:%d/%m/%Y}",
        f"Due Date: {due:%d/%m/%Y}" if due else "",
        "",
        "-" * 68,
        f"{'Description':<38}{'Qty':>6}{'Rate':>11}{'Amount':>13}",
        "-" * 68,
    ]
    for i in e["line_items"]:
        lines.append(f"{i['description']:<38}{i['quantity']:>6g}{inr(i['unit_price']):>11}{inr(i['amount']):>13}")
    lines += ["-" * 68, f"{'Taxable Value:':>55}{inr(e['subtotal']):>13}"]
    for label, amt in parts:
        lines.append(f"{label + ':':>55}{inr(amt):>13}")
    if round_off:
        lines.append(f"{'Round off:':>55}{inr(round_off):>13}")
    lines += [f"{'TOTAL (INR):':>55}{inr(e['total']):>13}", "", "Thank you for your business."]
    return "\n".join(l for l in lines if l is not None)


def layout_igst_simple(e, parts, round_off):
    dt = d(e["invoice_date"])
    lines = [
        e["vendor_name"].upper(),
        f"GSTIN {e['vendor_gstin']}",
        "",
        f"INVOICE # {e['invoice_number']}",
        f"Invoice Date: {dt.day:02d}-{dt:%b}-{dt.year}",
    ]
    if e["due_date"]:
        due = d(e["due_date"])
        lines.append(f"Payment Due: {due.day:02d}-{due:%b}-{due.year}")
    lines += ["", f"{'Item':<42}{'Qty':>5}{'Unit Price':>12}{'Line Total':>13}"]
    for i in e["line_items"]:
        lines.append(f"{i['description']:<42}{i['quantity']:>5g}{inr(i['unit_price']):>12}{inr(i['amount']):>13}")
    lines += ["", f"{'Subtotal':<59}{inr(e['subtotal']):>13}"]
    for label, amt in parts:
        lines.append(f"{label:<59}{inr(amt):>13}")
    lines.append(f"{'Grand Total (INR)':<59}{inr(e['total']):>13}")
    return "\n".join(lines)


def layout_messy_bill(e, parts, round_off):
    dt = d(e["invoice_date"])
    lines = [e["vendor_name"].lower(), "ph 9xxxxxxx40", "", f"bill no {e['invoice_number']}    dt {dt:%d-%m-%y}", ""]
    for i in e["line_items"]:
        lines.append(f"{i['description']} x {i['quantity']:g} @ {i['unit_price']:g} = {i['amount']:g}")
    lines += ["", f"total Rs {e['total']:g}/-", "(no gst)", "", "thank u, visit again"]
    return "\n".join(lines)


def layout_us_style(e, parts, round_off):
    dt, due = d(e["invoice_date"]), d(e["due_date"])
    lines = [
        e["vendor_name"],
        e["vendor_email"],
        "",
        "INVOICE",
        f"Invoice #: {e['invoice_number']}",
        f"Date: {MONTHS[dt.month - 1]} {dt.day}, {dt.year}",
        f"Due: {MONTHS[due.month - 1]} {due.day}, {due.year}",
        "Bill To: Sample Traders, Hyderabad, India",
        "",
        f"{'Description':<34}{'Qty':>5}{'Rate':>11}{'Amount':>12}",
    ]
    for i in e["line_items"]:
        lines.append(f"{i['description']:<34}{i['quantity']:>5g}{'$' + usd(i['unit_price']):>11}"
                     f"{'$' + usd(i['amount']):>12}")
    lines.append(f"{'Subtotal':<50}{'$' + usd(e['subtotal']):>12}")
    for label, amt in parts:
        lines.append(f"{label:<50}{'$' + usd(amt):>12}")
    lines += [f"{'Total Due (USD)':<50}{'$' + usd(e['total']):>12}"]
    return "\n".join(lines)


def layout_compact_line(e, parts, round_off):
    dt = d(e["invoice_date"])
    lines = [
        f"{e['vendor_name']} | GSTIN {e['vendor_gstin']}",
        f"Tax Invoice {e['invoice_number']} | {dt.isoformat()}"
        + (f" | due {e['due_date']}" if e["due_date"] else ""),
        "",
    ]
    for n, i in enumerate(e["line_items"], 1):
        lines.append(f"{n}. {i['description']} -- {i['quantity']:g} nos x Rs.{inr(i['unit_price'])}"
                     f" = Rs.{inr(i['amount'])}")
    tax_text = ", ".join(f"{label} Rs.{inr(amt)}" for label, amt in parts)
    lines += ["", f"Sub-total Rs.{inr(e['subtotal'])}; {tax_text}", f"Net payable: Rs.{inr(e['total'])}"]
    return "\n".join(lines)


def layout_email_footer(e, parts, round_off):
    dt = d(e["invoice_date"])
    due = d(e["due_date"])
    g = e["vendor_gstin"]
    lines = [
        f"Invoice from {e['vendor_name']}",
        "",
        f"Reference: {e['invoice_number']}",
        f"Issued on the {ordinal(dt.day)} of {MONTHS[dt.month - 1]} {dt.year}; "
        f"please pay by {ordinal(due.day)} {MONTHS[due.month - 1]} {due.year}.",
        "",
    ]
    for i in e["line_items"]:
        lines.append(f"* {i['description']}: {i['quantity']:g} @ ₹{inr(i['unit_price'])} = ₹{inr(i['amount'])}")
    lines += ["", f"Amount before tax: ₹{inr(e['subtotal'])}"]
    for label, amt in parts:
        lines.append(f"{label}: ₹{inr(amt)}")
    lines += [f"Total amount: ₹{inr(e['total'])}", "", "--"]
    if g:  # printed with spaces, as some small vendors do
        lines.append(f"GST No. {g[:2]} {g[2:7]} {g[7:11]} {g[11:]}")
    lines.append(f"Questions? Write to {e['vendor_email']}")
    return "\n".join(lines)


LAYOUTS = {
    "gst_table": layout_gst_table,
    "igst_simple": layout_igst_simple,
    "messy_bill": layout_messy_bill,
    "us_style": layout_us_style,
    "compact_line": layout_compact_line,
    "email_footer": layout_email_footer,
}


# ---------------------------------------------------------------------------
# Writing files
# ---------------------------------------------------------------------------


def _font(size: int = 20):
    for name in ("consola.ttf", "DejaVuSansMono.ttf", "cour.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def render_image(text: str) -> Image.Image:
    """Draw the invoice text on a white page, like a scan."""
    font = _font()
    lines = text.splitlines()
    width = max(int(font.getlength(l)) for l in lines) + 80
    height = 30 * len(lines) + 80
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    for n, line in enumerate(lines):
        draw.text((40, 40 + 30 * n), line, fill=(20, 20, 20), font=font)
    return img


def main() -> None:
    DATASET_DIR.mkdir(exist_ok=True)
    for old in DATASET_DIR.glob("case_*"):
        old.unlink()

    truth = []
    for case in CASES:
        info = compute(case)
        text = LAYOUTS[case["layout"]](info["expected"], info["tax_parts"], info["round_off"])
        file_name = f"case_{case['id']}.{case['fmt']}"
        path = DATASET_DIR / file_name
        if case["fmt"] == "txt":
            path.write_text(text + "\n", encoding="utf-8")
        elif case["fmt"] == "png":
            render_image(text).save(path)
        else:
            render_image(text).save(path, "PDF", resolution=150)
        truth.append({
            "id": case["id"],
            "file": file_name,
            "layout": case["layout"],
            "format": case["fmt"],
            "expected": info["expected"],
            "expected_codes": case["codes"],
        })

    (DATASET_DIR / "truth.json").write_text(json.dumps(truth, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {len(truth)} cases to {DATASET_DIR}")


if __name__ == "__main__":
    main()
