"""Cleaning and matching company names.

Indian listings write the same company in lots of ways: "Ltd." or "Limited", "&" or "and",
"(India)" or "India". Old BSE price files even cut names to about 12 characters ("DEWAN H.FIN."
is Dewan Housing Finance). These helpers turn names into word lists that can be compared, and
decide when two names are the same company.
"""
import re

from rapidfuzz.distance import Levenshtein

# Common abbreviations in exchange and IBBI names. "lndia" (lower-case L) is a typo in
# NSE's own list (Jenson & Nicholson).
ABBREV = {"SPG": "SPINNING", "MFG": "MANUFACTURING", "ENGG": "ENGINEERING",
          "INTL": "INTERNATIONAL", "LNDIA": "INDIA"}
# BSE cuts long names at 30 characters, so "LIMITED" can end up as "LT" or "LIMI".
LEGAL_TAIL = {"LIMITED", "LTD", "LIMITE", "LIMIT", "LIMI", "LIM", "LI", "LT"}


def norm(name) -> str:
    """Upper case, '&' -> AND, '(I)' -> INDIA, no punctuation, 'Ltd' -> LIMITED, and a short
    abbreviation in brackets at the end dropped ("Moser Baer India Limited (MBIL)")."""
    s = str(name).upper().replace("&", " AND ")
    s = re.sub(r"\(\s*I\s*\)", " INDIA ", s)
    s = re.sub(r"\(\s*(?!INDIA\s*\))[A-Z][A-Z.]{1,7}\s*\)\s*$", " ", s)
    s = re.sub(r"[^A-Z0-9 ]", " ", s)
    s = re.sub(r"\bLTD\b", "LIMITED", s)
    return re.sub(r"\s+", " ", s).strip()


def words(name) -> list[str]:
    """The name as a list of words, minus 'The', 'M/s', the legal suffix and any plural s."""
    s = re.sub(r"^M S ", "", norm(name))
    toks = [ABBREV.get(t, t) for t in s.split() if t != "THE"]
    while toks and toks[-1] in LEGAL_TAIL:
        toks.pop()
    return [t[:-1] if len(t) > 3 and t.endswith("S") else t for t in toks]


def key(name) -> str:
    """A compact key. Two names with the same key differ only in spacing, dots or plurals."""
    return "".join(words(name))


def same_name(a, b) -> bool:
    """True when a and b are the same name written differently.

    Allows spacing, punctuation, The/M/s, Ltd/Limited, plurals, and one typo in one word of
    four or more letters ("Papaer" for "Paper"). The first word has to match exactly, since
    that's usually where unrelated companies differ ("Seam" vs "Sam Industries").
    """
    wa, wb = words(a), words(b)
    if not wa or not wb:
        return False
    if "".join(wa) == "".join(wb):
        return True
    if len(wa) != len(wb) or wa[0] != wb[0]:
        return False
    diff = [(x, y) for x, y in zip(wa, wb) if x != y]
    return len(diff) == 1 and max(map(len, diff[0])) >= 4 and Levenshtein.distance(*diff[0]) == 1


def _in_order(short: str, full: str) -> bool:
    """True if the letters of `short` appear in `full` in the same order (STL in STEEL)."""
    rest = iter(full)
    return all(ch in rest for ch in short)


def abbreviates(short, full, loose=False) -> bool:
    """Could a short exchange name stand for this full name?

    Strict: each short word must be the start of the matching full word ('SINTEX IND.' ->
    Sintex Industries, 'MOHOTAIND' -> Mohota Industries). Loose also accepts dropped letters
    ('BHUSHAN STL', 'REL.CAPITAL', 'JPINFRATEC'). Either way this only suggests candidates.
    Every hit still gets checked against the dates and the CIN.
    """
    s, f = words(short), words(full)
    if not s or not f:
        return False
    if loose:
        fits = lambda a, b: a[0] == b[0] and _in_order(a, b)
    else:
        fits = lambda a, b: b.startswith(a)
    if 2 <= len(s) <= len(f) and (fits(s[0], f[0]) if loose else s[0] == f[0]):
        return all(fits(sw, fw) for sw, fw in zip(s[1:], f[1:]))
    joined_s, joined_f = "".join(s), "".join(f)
    # a glued name ("MONNETISPA") has to run past the first word, or "RELIANCE" on its
    # own would match every Reliance company
    if len(s) != 1 or len(joined_s) <= len(f[0]):
        return False
    return joined_f.startswith(joined_s) or (loose and len(joined_s) >= 8 and fits(joined_s, joined_f))
