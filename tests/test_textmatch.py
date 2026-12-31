"""Finding company names inside SEBI order titles."""
from indiaew.textmatch import NameFinder


def test_finds_whole_names_only():
    finder = NameFinder({"Future Retail Limited": "INE752P", "India Cements Ltd": "INE383A",
                         "Shree Ltd": "SHORT", "Retail Limited": "TOO_SHORT"})
    assert finder.find("Order in the matter of Future Retail Ltd. and others") == {"INE752P"}
    assert finder.find("Settlement order in respect of The India Cements Limited") == {"INE383A"}


def test_short_names_are_skipped():
    # one word, or fewer than eight letters, would match almost any title
    finder = NameFinder({"Shree Ltd": "SHORT", "Ruchi": "ONE_WORD"})
    assert finder.find("Order in the matter of Shree Ruchi Agro Limited") == set()


def test_words_must_be_consecutive():
    finder = NameFinder({"Reliance Capital Limited": "INE013A"})
    assert finder.find("Reliance Home Finance and Capital markets") == set()
