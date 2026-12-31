"""Finding the standalone auditor's report and its CARO annexure inside an annual report."""

from indiaew import annual_reports as ar

REPORT = ("INDEPENDENT AUDITOR'S REPORT To the Members of ABC Steels Limited Report on the Audit of the "
          "Standalone Financial Statements Opinion We have audited the standalone financial statements")


def test_finds_the_standalone_report_and_stops_at_the_balance_sheet():
    pages = ["Chairman's letter", "Directors' report ... auditor's report is attached",
             REPORT, "Key audit matters ...", "Annexure A referred to in our report: Companies (Auditor's Report) Order, 2020",
             "(vii) undisputed statutory dues ...", "Balance Sheet as at 31st March 2024 EQUITY AND LIABILITIES", "Notes"]
    assert ar.auditor_pages(pages) == (2, 5)
    assert ar.caro_found(" ".join(pages[2:6]))


def test_real_layouts():
    # curly apostrophes, the opinion naming "the Balance Sheet as at", and a balance sheet signed
    # "as per our report of even date ... Chartered Accountants"
    opening = ("INDEPENDENT AUDITOR’S REPORT To the Members of KSK Ltd Opinion We have audited the standalone "
               "financial statements, which comprise the Balance Sheet as at March 31, 2018")
    pages = [opening, "Report on Other Legal and Regulatory Requirements: the Companies (Auditor’s Report) Order, 2016",
             "Annexure A ... according to the information and explanations given to us ...",
             "BALANCE SHEET AS AT 31 MARCH 2018 EQUITY AND LIABILITIES Non-current assets ... As per our report of even "
             "date For XYZ & Co Chartered Accountants"]
    assert ar.auditor_pages(pages) == (0, 2)
    assert ar.caro_found(" ".join(pages[:3]))


def test_other_openings():
    variants = ["INDEPENDENT AUDITOR‟S REPORT To, The Members of X Ltd Report on the Audit of the Standalone Financial "
                "Statements Opinion We have audited the accompanying standalone financial statements",
                "INDEPENDENT AUDITOR’S OPINION To the Members of X Ltd Report on the Standalone Financial Statements We "
                "have audited the accompanying standalone Ind AS financial statements",
                "Independent Auditor’s Report The Members of X Ltd Report on the IND AS Financial Statements 1. Qualified "
                "Opinion We have audited the accompanying Ind AS financial statements"]
    for v in variants:
        assert ar.auditor_pages(["Directors' report", v, "Balance Sheet EQUITY AND LIABILITIES"]) == (1, 1), v[:40]
    # heading on one page, first sentence on the next
    assert ar.auditor_pages(["INDEPENDENT AUDITORS' REPORT TO THE MEMBERS,", "We have audited the financial statements of",
                             "EQUITY AND LIABILITIES Non-current assets"]) == (0, 1)


def test_statement_on_qualifications_is_not_the_start():
    # it names "the Auditors Report on the Standalone Financial Statements" but is not the report
    page = "Statement on Impact of Audit Qualifications ... Relevant para of the Auditors Report on the Standalone Financial Statements"
    assert ar.auditor_pages([page, "Details of audit qualification"]) is None


def test_repeated_pages_are_kept_once():
    assert ar.unique_pages(["a", "a", "b", "b", "a"]) == ["a", "b", "a"]


def test_skips_the_consolidated_report():
    consolidated = REPORT.replace("Standalone Financial Statements", "Consolidated Financial Statements")
    pages = ["...", consolidated, "...", "Balance Sheet EQUITY AND LIABILITIES", REPORT, "Opinion", "Balance Sheet EQUITY AND LIABILITIES"]
    assert ar.auditor_pages(pages) == (4, 5)


def test_a_mention_alone_is_not_the_start():
    # the directors' report mentions the auditor's report but does not open it
    pages = ["the Independent Auditor's Report for the year is unmodified", "Balance Sheet as at 31 March"]
    assert ar.auditor_pages(pages) is None
