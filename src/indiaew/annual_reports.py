"""The two parts of an Indian annual report that the LLM stage reads: the standalone
independent auditor's report and its CARO annexure (the Companies (Auditor's Report) Order).

auditor_pages() works on plain page texts, so it can be tested without a PDF.
"""
import re

# Where the report starts: its heading ("Independent Auditor's Report", "Auditors' Report", "Report on
# the Audit of the Standalone Financial Statements") plus its first sentence ("We have audited the
# accompanying standalone financial statements") on the same page or the next. The heading on its
# own isn't enough, because the directors' report and the statement on audit qualifications mention it too.
APOSTROPHE = "['’‘`‟]?"  # Auditor's, Auditors', Auditor’s, Auditor‟s
START = re.compile(rf"auditor{APOSTROPHE}s?{APOSTROPHE}\s*(?:report|opinion)|"
                   r"report\s+on\s+the\s+(?:audit\s+of\s+(?:the\s+)?)?(?:standalone\s+)?(?:ind\s*as\s+)?financial\s+statements", re.I)
# short on purpose: broken "fi" ligatures turn "financial" into "￾inancial" in some PDFs
AUDITED = re.compile(r"we\s+have\s+audited\s+the(?![a-z])", re.I)
CONSOLIDATED = re.compile(r"consolidated\s+(?:ind\s*as\s+)?financial\s+statements", re.I)
CARO = re.compile(rf"companies\s*\(\s*auditor{APOSTROPHE}s?{APOSTROPHE}\s*report\s*\)\s*order", re.I)
# The balance sheet that comes right after the report and its annexures. "the Balance Sheet as at"
# isn't enough, since the opinion paragraph says that too, so the page also mustn't have any of
# the report's own wording.
STATEMENTS = re.compile(r"equity\s+and\s+liabilities|non[-\s]?current\s+assets", re.I)
REPORT_WORDING = re.compile(r"annexure|the\s+order|we\s+report|in\s+our\s+opinion|"
                            r"according\s+to\s+the\s+information\s+and\s+explanations", re.I)
MAX_PAGES = 16  # an auditor's report with both annexures is rarely longer than this



def auditor_pages(pages: list[str]) -> tuple[int, int] | None:
    """First and last page (0-based, inclusive) of the standalone auditor's report and its annexures.

    In Indian annual reports the standalone report comes first, so a start page that talks about
    consolidated statements is skipped. The section ends just before the balance sheet, or after
    MAX_PAGES pages, whichever comes first.
    """
    heading = [i for i, t in enumerate(pages) if START.search(t) and not CONSOLIDATED.search(t[:1500])]
    # Take the first heading that has the opening sentence on its page or the next one. If the next
    # page is a full start on its own (heading and sentence), use that; this page only mentioned the report.
    start = None
    for i in heading:
        if AUDITED.search(pages[i]):
            start = i
        elif i + 1 < len(pages) and AUDITED.search(pages[i + 1]):
            start = i + 1 if START.search(pages[i + 1]) else i
        if start is not None:
            break
    if start is None:
        return None
    end = start
    for i in range(start + 1, min(len(pages), start + MAX_PAGES)):
        if STATEMENTS.search(pages[i]) and not REPORT_WORDING.search(pages[i]):
            break
        end = i
    return start, end


def unique_pages(pages: list[str]) -> list[str]:
    """Drop pages identical to the one before (some PDFs carry every spread twice)."""
    return [t for i, t in enumerate(pages) if i == 0 or t != pages[i - 1]]


def caro_found(text: str) -> bool:
    return bool(CARO.search(text))
