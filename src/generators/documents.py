"""Domain 3: synthetic invoices with itemized tables, drawn with Pillow."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFont

from ..schema import AnswerType, DomainType, PerturbationType
from .base import BaseTaskGenerator, GroupSpec, derive_seed

VENDORS = (
    ("Northwind Industrial Supply", "1200 Market Street, Suite 400, Denver CO"),
    ("Apex Components Ltd.", "77 Harbour Road, Unit 12, Leeds UK"),
    ("BlueRiver Lab Services", "9 Science Park Drive, Cambridge MA"),
    ("Summit Office Partners", "450 Commerce Blvd, Austin TX"),
    ("Cobalt Electronics GmbH", "Industriestrasse 18, Stuttgart DE"),
    ("Greenfield Packaging Co.", "31 Mill Lane, Pune MH"),
)
CUSTOMERS = ("Orion Data Systems", "Kestrel Logistics", "Helix Biotech", "Lumen Retail Group",
             "Meridian Health", "Vertex Manufacturing")
ITEMS = ("Steel Bolts M8", "Copper Wire 2mm", "LED Panel 40W", "Thermal Paste", "Server Rack Rail",
         "Ethernet Cable 5m", "USB-C Dock", "Label Printer Roll", "Safety Gloves", "HEPA Air Filter",
         "Hydraulic Hose", "Torque Wrench", "Printer Toner", "Pipette Tips", "Solder Spool",
         "Cable Ties x100", "Fiber Patch Cord", "Ergonomic Chair", "Monitor Arm", "Desk Lamp")
TAX_RATES = (5.0, 6.5, 7.5, 8.0, 10.0, 12.5, 18.0)
QUESTION_KINDS = ("line_total", "sum_two", "max_line", "audit")
DIFFICULTY = {"line_total": "easy", "sum_two": "medium", "max_line": "medium", "audit": "hard"}

WIDTH = 850
ROW_H = 42
TABLE_TOP = 230
COL_NAME_X, COL_QTY_R, COL_UNIT_R, COL_TOTAL_R = 60, 470, 630, 790


def money(cents: int) -> str:
    sign = "-" if cents < 0 else ""
    cents = abs(int(cents))
    return f"{sign}${cents // 100:,}.{cents % 100:02d}"


def cents_to_str(cents: int) -> str:
    return f"{cents / 100:.2f}"


def tax_cents(subtotal_cents: int, rate_pct: float) -> int:
    """Half-up rounding in integer arithmetic (basis points)."""
    bp = int(round(rate_pct * 100))
    return (subtotal_cents * bp + 5000) // 10000


@lru_cache(maxsize=32)
def get_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    try:
        return ImageFont.load_default(size=size)
    except (TypeError, OSError, AttributeError, ImportError):
        return ImageFont.load_default()


class DocumentTaskGenerator(BaseTaskGenerator):
    domain = DomainType.DOCUMENT

    # ------------------------------------------------------------------ spec
    def build_spec(self, rng: np.random.Generator, seed: int) -> GroupSpec:
        vendor_idx = int(rng.integers(len(VENDORS)))
        customer = CUSTOMERS[int(rng.integers(len(CUSTOMERS)))]
        invoice_id = f"INV-{int(rng.integers(10000, 100000))}"
        date = f"2026-{int(rng.integers(1, 13)):02d}-{int(rng.integers(1, 29)):02d}"
        n = int(rng.integers(4, 9))
        while True:
            names = [ITEMS[i] for i in rng.choice(len(ITEMS), size=n, replace=False)]
            qty = [int(q) for q in rng.integers(1, 25, size=n)]
            unit = [int(u) for u in rng.integers(250, 25000, size=n)]
            totals = [q * u for q, u in zip(qty, unit)]
            if len(set(totals)) == n:
                break
        items = [{"name": nm, "qty": q, "unit_price_cents": u, "line_total_cents": t}
                 for nm, q, u, t in zip(names, qty, unit, totals)]
        subtotal = sum(totals)
        rate = TAX_RATES[int(rng.integers(len(TAX_RATES)))]
        tax = tax_cents(subtotal, rate)
        true_grand = subtotal + tax

        kind = QUESTION_KINDS[int(rng.integers(len(QUESTION_KINDS)))]
        discrepancy = False
        printed = true_grand
        if kind == "audit" and rng.random() < 0.5:
            discrepancy = True
            printed = true_grand + int(rng.integers(100, 5001)) * (1 if rng.random() < 0.5 else -1)

        if kind == "line_total":
            i = int(rng.integers(n))
            params: dict[str, Any] = {"item": names[i]}
            question = f"What is the Line Total for '{names[i]}' on this invoice?"
            gt, atype = cents_to_str(totals[i]), AnswerType.NUMBER
        elif kind == "sum_two":
            i, j = (int(x) for x in rng.choice(n, size=2, replace=False))
            params = {"items": [names[i], names[j]]}
            question = f"What is the sum of the Line Totals for '{names[i]}' and '{names[j]}'?"
            gt, atype = cents_to_str(totals[i] + totals[j]), AnswerType.NUMBER
        elif kind == "max_line":
            params = {}
            question = "Which item has the highest Line Total on this invoice?"
            gt, atype = names[int(np.argmax(totals))], AnswerType.STRING
        else:
            params = {}
            question = "Does the printed Grand Total match Subtotal + Tax? Answer Yes or No."
            gt, atype = ("No" if discrepancy else "Yes"), AnswerType.BOOLEAN

        metadata = {
            "invoice_id": invoice_id,
            "date": date,
            "vendor": VENDORS[vendor_idx][0],
            "vendor_address": VENDORS[vendor_idx][1],
            "customer": customer,
            "items": items,
            "subtotal_cents": subtotal,
            "tax_rate_pct": rate,
            "tax_cents": tax,
            "true_grand_total_cents": true_grand,
            "printed_grand_total_cents": printed,
            "has_discrepancy": discrepancy,
            "question_kind": kind,
            "params": params,
        }
        return GroupSpec(sub_type=f"invoice_{kind}", difficulty=DIFFICULTY[kind], question=question,
                         ground_truth=gt, answer_type=atype, metadata=metadata, tolerance=0.01)

    # ---------------------------------------------------------------- render
    def render(self, spec: GroupSpec, perturbation: PerturbationType, seed: int) -> Image.Image:
        md = spec.metadata
        rng = np.random.default_rng(derive_seed(seed, "doc-render", perturbation.value))
        clutter = perturbation == PerturbationType.VISUAL_CLUTTER
        items = md["items"]
        height = TABLE_TOP + ROW_H * (len(items) + 1) + 260
        img = Image.new("RGB", (WIDTH, height), "white")
        d = ImageDraw.Draw(img)
        f_title, f_vendor, f_body, f_small, f_total = get_font(34), get_font(24), get_font(16), get_font(13), get_font(19)
        ink, muted = (17, 24, 39), (75, 85, 99)

        def right(text: str, x_right: int, y: int, font: Any, fill: tuple[int, int, int] = ink) -> None:
            d.text((x_right - d.textlength(text, font=font), y), text, font=font, fill=fill)

        d.text((50, 40), md["vendor"], font=f_vendor, fill=ink)
        d.text((50, 74), md["vendor_address"], font=f_small, fill=muted)
        right("INVOICE", WIDTH - 50, 34, f_title, (30, 64, 175))
        right(f"Invoice #: {md['invoice_id']}", WIDTH - 50, 88, f_body)
        right(f"Date: {md['date']}", WIDTH - 50, 112, f_body)
        right("Terms: Net 30", WIDTH - 50, 136, f_body)
        d.text((50, 120), "Bill To:", font=f_small, fill=muted)
        d.text((50, 140), md["customer"], font=f_body, fill=ink)
        d.line([(50, 190), (WIDTH - 50, 190)], fill=(203, 213, 225), width=2)

        d.rectangle([50, TABLE_TOP, WIDTH - 50, TABLE_TOP + ROW_H], fill=(226, 232, 240))
        ty = TABLE_TOP + 12
        d.text((COL_NAME_X, ty), "Item Name", font=f_body, fill=ink)
        right("Qty", COL_QTY_R, ty, f_body)
        right("Unit Price", COL_UNIT_R, ty, f_body)
        right("Line Total", COL_TOTAL_R, ty, f_body)
        for r, it in enumerate(items):
            y = TABLE_TOP + ROW_H * (r + 1)
            if r % 2 == 1:
                d.rectangle([50, y, WIDTH - 50, y + ROW_H], fill=(248, 250, 252))
            d.line([(50, y + ROW_H), (WIDTH - 50, y + ROW_H)], fill=(226, 232, 240), width=1)
            d.text((COL_NAME_X, y + 12), it["name"], font=f_body, fill=ink)
            right(str(it["qty"]), COL_QTY_R, y + 12, f_body)
            right(money(it["unit_price_cents"]), COL_UNIT_R, y + 12, f_body)
            right(money(it["line_total_cents"]), COL_TOTAL_R, y + 12, f_body)

        y = TABLE_TOP + ROW_H * (len(items) + 1) + 24
        right("Subtotal", COL_UNIT_R, y, f_body, muted)
        right(money(md["subtotal_cents"]), COL_TOTAL_R, y, f_body)
        right(f"Tax ({md['tax_rate_pct']:g}%)", COL_UNIT_R, y + 30, f_body, muted)
        right(money(md["tax_cents"]), COL_TOTAL_R, y + 30, f_body)
        d.line([(430, y + 62), (WIDTH - 50, y + 62)], fill=ink, width=2)
        right("Grand Total", COL_UNIT_R, y + 74, f_total)
        right(money(md["printed_grand_total_cents"]), COL_TOTAL_R, y + 74, f_total)
        d.text((50, height - 60), "Payment terms: Net 30 - Thank you for your business.", font=f_small, fill=muted)

        if clutter:
            img = self._apply_clutter(img, rng, len(items))
        return img

    @staticmethod
    def _apply_clutter(img: Image.Image, rng: np.random.Generator, n_items: int) -> Image.Image:
        w, h = img.size
        # Horizontal scan lines via multiply so dark text remains intact.
        lines = Image.new("RGB", (w, h), "white")
        ld = ImageDraw.Draw(lines)
        for y in range(int(rng.integers(0, 6)), h, 6):
            ld.line([(0, y), (w, y)], fill=(214, 214, 214), width=1)
        img = ImageChops.multiply(img, lines)

        d = ImageDraw.Draw(img)
        for i in range(4):
            m = 8 + i * 5
            d.rectangle([m, m, w - 1 - m, h - 1 - m], outline=(110, 110, 110), width=1)
        table_bottom = TABLE_TOP + ROW_H * (n_items + 1)
        for x in (50, COL_NAME_X + 300, COL_QTY_R + 10, COL_UNIT_R + 10, w - 50):
            d.line([(x, TABLE_TOP), (x, table_bottom)], fill=(120, 120, 120), width=1)
        d.rectangle([46, TABLE_TOP - 4, w - 46, table_bottom + 4], outline=(90, 90, 90), width=2)

        base = img.convert("RGBA")
        for text, color, center, angle in (
            ("PAID", (200, 30, 30, 120), (int(w * 0.62), int(h - 170 + rng.integers(-20, 20))),
             float(rng.uniform(-24, -12))),
            ("COPY", (29, 78, 216, 95), (int(w * 0.33), int(TABLE_TOP + 60 + rng.integers(0, 40))),
             float(rng.uniform(10, 22))),
        ):
            font = get_font(64)
            tmp = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
            tw = int(tmp.textlength(text, font=font))
            stamp = Image.new("RGBA", (tw + 60, 110), (0, 0, 0, 0))
            sd = ImageDraw.Draw(stamp)
            sd.rectangle([4, 4, tw + 55, 105], outline=color, width=6)
            sd.text((30, 18), text, font=font, fill=color)
            stamp = stamp.rotate(angle, expand=True, resample=Image.Resampling.BICUBIC)
            layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
            layer.paste(stamp, (center[0] - stamp.width // 2, center[1] - stamp.height // 2), stamp)
            base = Image.alpha_composite(base, layer)
        return base.convert("RGB")
