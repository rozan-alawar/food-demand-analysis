"""Shared style for client-facing figures (Arabic, right-to-left titles).

Palette: dataviz reference palette, validated with validate_palette.js
(blue/orange pass all CVD checks; orange is < 3:1 on white, so every orange
mark carries a direct label).
"""
from pathlib import Path
from typing import Optional

import arabic_reshaper
import matplotlib.pyplot as plt
from bidi.algorithm import get_display

FIGURES = Path(__file__).resolve().parent.parent / "reports" / "figures"

BLUE = "#257de0"       # series 1 / focus
ORANGE = "#f47230"     # series 2 / comparison (needs direct labels)
GREY = "#9AA0A6"       # context
LIGHT_GREY = "#D9DCE0"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#EBEBEB"

CATEGORY_AR = {
    "Beverages": "مشروبات", "Rice Bowl": "أطباق أرز", "Sandwich": "سندويتشات",
    "Salad": "سلطات", "Pizza": "بيتزا", "Other Snacks": "وجبات خفيفة أخرى",
    "Starters": "مقبلات", "Extras": "إضافات", "Seafood": "مأكولات بحرية",
    "Desert": "حلويات", "Pasta": "باستا", "Soup": "شوربة", "Fish": "سمك",
    "Biryani": "برياني",
}


def ar(text: str) -> str:
    """Shape and reorder Arabic text so matplotlib draws it correctly (line by line)."""
    return "\n".join(get_display(arabic_reshaper.reshape(line)) for line in text.split("\n"))


def apply_style() -> None:
    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": 10,
        "axes.edgecolor": LIGHT_GREY,
        "axes.labelcolor": TEXT_2,
        "axes.titlecolor": TEXT,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "legend.frameon": False,
        "figure.dpi": 110,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
    })


TITLE_IN = 0.30      # inches from the top edge to the headline baseline
SUBTITLE_IN = 0.58   # inches from the top edge to the subtitle baseline
HEADER_IN = 0.80     # header band reserved above the plot


def titles(fig, title: str, subtitle: Optional[str] = None) -> None:
    """Right-aligned headline (the finding) + optional muted subtitle, fixed in inches."""
    h = fig.get_figheight()
    fig.text(0.99, 1 - TITLE_IN / h, ar(title), ha="right", va="baseline",
             fontsize=13, fontweight="bold", color=TEXT)
    if subtitle:
        fig.text(0.99, 1 - SUBTITLE_IN / h, ar(subtitle), ha="right", va="baseline",
                 fontsize=9.5, color=TEXT_2)


def save(fig, name: str) -> Path:
    fig.tight_layout(rect=(0, 0, 1, 1 - HEADER_IN / fig.get_figheight()))
    path = FIGURES / name
    fig.savefig(path)
    return path
