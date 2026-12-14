import html

import pandas as pd

from dashboard.constants import GENERIC_CATS


def fmt_int(n: float) -> str:
    """intero con il punto per le migliaia, all'italiana."""
    return f"{int(round(n)):,}".replace(",", ".")


def fmt_dec(x: float, d: int = 1) -> str:
    """numero con d decimali, virgola decimale e punto per le migliaia."""
    return f"{x:,.{d}f}".replace(",", "§").replace(".", ",").replace("§", ".")


def fmt_signed(x: float, d: int = 2) -> str:
    """come fmt_dec ma sempre con il segno davanti."""
    return ("+" if x >= 0 else "-") + fmt_dec(abs(x), d)


def fmt_pct(x: float, d: int = 1) -> str:
    """frazione (0,25) scritta come percentuale (25,0%)."""
    return fmt_dec(x * 100, d) + "%"


def esc(s: object) -> str:
    """testo sicuro da inserire nell'html."""
    return html.escape(str(s), quote=True)


def plural(n: float, one: str, many: str) -> str:
    """numero seguito dal singolare o dal plurale giusto."""
    return f"{fmt_int(n)} {one if int(n) == 1 else many}"


def cat_list(cats: str) -> list[str]:
    """categorie yelp di un locale, senza le generiche restaurants e food."""
    return [c.strip() for c in str(cats).split(",") if c.strip() and c.strip() not in GENERIC_CATS]


def short_cats(cats: str, n: int = 3) -> str:
    """le prime n categorie, con i puntini se ce ne sono altre."""
    parts = cat_list(cats)
    return ", ".join(parts[:n]) + ("…" if len(parts) > n else "")


def cats_html(cats: str, n: int = 3) -> str:
    """le prime n categorie: un clic le mostra tutte, un altro le richiude."""
    parts = cat_list(cats)
    if len(parts) <= n:
        return esc(", ".join(parts))
    return ('<details class="expand"><summary>'
            f'<span class="short">{esc(", ".join(parts[:n]))} <span class="more">+{len(parts) - n}</span></span>'
            f'<span class="full">{esc(", ".join(parts))} <span class="more">meno</span></span>'
            '</summary></details>')


def chips_html(items: list[str], n: int = 12) -> str:
    """chip delle categorie: le prime n, le altre si aprono con un clic su «+n altre»."""
    def chips(xs: list[str]) -> str:
        return "".join(f'<span class="chip">{esc(c)}</span>' for c in xs)
    if len(items) <= n:
        return chips(items)
    return ('<details class="expand"><summary>'
            f'<span class="short">{chips(items[:n])}<span class="chip chip-more">+{len(items) - n} altre</span></span>'
            f'<span class="full">{chips(items)}<span class="chip chip-more">mostra meno</span></span>'
            '</summary></details>')


def price_text(p) -> str:
    """fascia di prezzo come simboli del dollaro, trattino se manca."""
    return "$" * int(p) if pd.notna(p) else "—"
