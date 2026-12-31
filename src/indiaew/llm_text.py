"""What the LLM stage reads: the auditor's report with just one annexure cut out.

The annexure on internal financial controls over financial reporting is long and nearly always
boilerplate, so it goes. It's cut to the end of the text, or up to the CARO annexure if CARO
comes after it. Everything else stays as it is: the opinion, material uncertainty, emphasis of
matter, key audit matters, other matters, the report on other legal requirements, and CARO.
Opinions on internal financial controls leave with that annexure. They aren't part of this study.

An earlier version also cut the standard "responsibilities" paragraphs from the middle of the
report. Checked on 500 real reports, that lost real statements (before 2018 the opinion comes
after those paragraphs, and their wording varies), so it was dropped. A gold set has to see
everything.
"""
import re

AP = "['’‘`‟]?"
IFC = re.compile(r"report\s+on\s+the\s+internal\s+financial\s+controls?\s+(?:over\s+financial\s+reporting\s+)?under\s+"
                 r"clause\s*\(i\)\s*of\s+sub[-\s]?section\s*\(?3\)?\s*of\s+section\s+143", re.I)
# CARO-ish wording after the controls annexure means CARO follows it, so we can't just cut to the end
CARO_LIKE = re.compile(rf"companies\s*\(\s*auditor{AP}s?{AP}\s*report\s*\)\s*order|statutory\s+dues|repayment\s+of\s+(?:loans|dues)"
                       r"|physical(?:ly)?\s+verifi|title\s+deeds|\bthe\s+order\b|cash\s+loss|default", re.I)


# where CARO starts: an "Annexure" heading followed by CARO's opening lines,
# e.g. "(i) (a) The Company has maintained proper records"
NEXT_ANNEXURE = re.compile(r"annexure", re.I)
CARO_START = re.compile(rf"companies\s*\(\s*auditor{AP}s?{AP}\s*report\s*\)\s*order|\(\s*(?:i|1)\s*\)\s*\(\s*a\s*\)|fixed\s+assets|property,?\s+plant", re.I)


def compact(text: str) -> str:
    """Squeeze the whitespace and cut the controls annexure (see the top of this file)."""
    # the PDF reader writes a hyphen broken across a line as U+FFFE ("sub￾section")
    text = re.sub(r"\s+", " ", (text or "").replace("￾", "-")).strip()
    ifc = IFC.search(text)
    if not ifc or ifc.start() < len(text) // 3:  # no annexure, or too early in the text to be it
        return text
    if not CARO_LIKE.search(text, ifc.end()):  # it's the last thing in the report
        return text[:ifc.start()] + " [annexure on internal financial controls omitted]"
    for nxt in NEXT_ANNEXURE.finditer(text, ifc.end()):
        if CARO_START.search(text[nxt.start():nxt.start() + 500]):
            return text[:ifc.start()] + " [annexure on internal financial controls omitted] " + text[nxt.start():]
    return text  # couldn't find where CARO starts, so keep everything
