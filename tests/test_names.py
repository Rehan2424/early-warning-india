"""Company names as the exchanges, NSE and IBBI write them."""
import pytest

from indiaew import names


def test_norm():
    assert names.norm("Sintex Inds. Ltd.") == "SINTEX INDS LIMITED"
    assert names.norm("Jenson & Nicholson (India) Ltd") == "JENSON AND NICHOLSON INDIA LIMITED"


def test_india_in_brackets_and_trailing_abbreviation():
    # IBBI and the exchanges wrote Moser Baer in these two ways
    assert names.norm("Moser-Baer (I) Limited") == "MOSER BAER INDIA LIMITED"
    assert names.norm("Moser Baer India Limited (MBIL)") == "MOSER BAER INDIA LIMITED"


def test_words_drop_prefix_suffix_and_plurals():
    assert names.words("The Sirpur Paper Mills Ltd.") == ["SIRPUR", "PAPER", "MILL"]
    assert names.words("M/s Vandanaa Udhyog Ltd") == ["VANDANAA", "UDHYOG"]
    # BSE cuts long names at 30 characters, leaving part of "LIMITED"
    assert names.words("ASTRON PAPER & BOARD MILL LIMI") == ["ASTRON", "PAPER", "AND", "BOARD", "MILL"]


def test_key_ignores_spacing_and_dots():
    assert names.key("Jalan Transolutions (India) Ltd.") == names.key("JALAN TRANSOLUTIONS INDIA LIMITED")


@pytest.mark.parametrize("a, b, same", [
    ("ABC Steels Ltd", "The ABC Steel Limited", True),
    ("The Sirpur Papaer Mills Limited", "Sirpur Paper Mills Ltd", True),   # one typo in a long word
    ("Seam Industries Ltd", "Sam Industries Ltd", False),                  # first words must match
    ("Shree Ram Steels", "Shree Ram Steel Tubes", False),
])
def test_same_name(a, b, same):
    assert names.same_name(a, b) is same


@pytest.mark.parametrize("short, full, strict, loose", [
    ("SINTEX IND.", "Sintex Industries Limited", True, True),
    ("DEWAN H.FIN.", "Dewan Housing Finance Corporation Limited", True, True),
    ("MOHOTAIND", "Mohota Industries Ltd", True, True),
    ("BHUSHAN STL", "Bhushan Steel Limited", False, True),
    ("REL.CAPITAL", "Reliance Capital Limited", False, True),
    ("JPINFRATEC", "Jaypee Infratech Limited", False, True),
    # a single word must run past the full name's first word, or RELIANCE would match every Reliance company
    ("RELIANCE", "Reliance Capital Limited", False, False),
    ("SINTEX IND.", "Sumeet Industries Limited", False, False),
])
def test_abbreviates(short, full, strict, loose):
    assert names.abbreviates(short, full) is strict
    assert names.abbreviates(short, full, loose=True) is loose
