"""Removing the final controls annexure from an auditor's report, and nothing else."""
from indiaew.llm_text import compact

OPINION = "Qualified Opinion We have audited ... Basis for Qualified Opinion As explained in note 51 ... "
STANDARD = "Auditor's Responsibilities for the Audit ... whether a material uncertainty exists ... "
LEGAL = "Report on Other Legal and Regulatory Requirements 1. As required by the Companies (Auditor's Report) Order, 2016 ... "
CARO = "Annexure A (vii) (a) undisputed statutory dues ... (ix) the Company has defaulted in repayment ... "
IFC = ("Annexure B Report on the Internal Financial Controls under Clause (i) of Sub-section 3 of Section 143 of the "
       "Companies Act, 2013 ... adequate internal financial controls ...")


def test_final_controls_annexure_goes_and_everything_else_stays():
    text = OPINION + STANDARD + LEGAL + CARO + IFC
    out = compact(text)
    assert out.startswith(" ".join((OPINION + STANDARD + LEGAL + CARO).split()))
    assert "adequate internal financial controls" not in out


def test_controls_annexure_before_a_named_caro_goes_up_to_it():
    text = OPINION + LEGAL + IFC + " Annexure B Companies (Auditor's Report) Order, 2020 (vii) dues ..."
    out = compact(text)
    assert "adequate internal financial controls" not in out and "Order, 2020 (vii) dues" in out


def test_without_a_recognisable_caro_heading_the_text_stays_whole():
    # CARO-like words after the controls annexure but no annexure heading that starts CARO: no cut
    text = OPINION + LEGAL + IFC + " we further report that statutory dues were paid ..."
    assert compact(text) == " ".join(text.split())


def test_caro_after_the_controls_annexure_without_its_name():
    text = OPINION + LEGAL + IFC + " Annexure B to the Auditors' Report (i) title deeds ... (vii) statutory dues ..."
    assert "statutory dues" in compact(text)


def test_without_a_controls_annexure_only_whitespace_changes():
    text = OPINION + "\n\n" + STANDARD + LEGAL + CARO
    assert compact(text) == " ".join(text.split())


def test_a_hyphen_broken_across_lines_is_read_as_a_hyphen():
    text = OPINION + LEGAL + CARO + IFC.replace("Sub-section", "Sub￾section")
    out = compact(text)
    assert "adequate internal financial controls" not in out and "￾" not in out


def test_controls_annexure_in_the_middle_goes_up_to_caro():
    text = (OPINION + LEGAL + IFC + " Opinion In our opinion the Company has adequate internal financial controls. "
            "Annexure B to the Independent Auditors' Report (i) (a) The Company has maintained proper records ... "
            "(vii) statutory dues ... (viii) the Company has defaulted in repayment ...")
    out = compact(text)
    assert "adequate internal financial controls" not in out
    assert "(i) (a) The Company has maintained proper records" in out and "has defaulted in repayment" in out
