"""Spot company names inside longer text (mostly SEBI order titles).

A name is found when all its words (after names.words cleans them) show up in the text back
to back, as whole words. Very short names, one word or under eight letters, are skipped.
"Shree" or "India" on its own would match nearly everything.
"""
from collections import defaultdict

from .names import words


class NameFinder:
    def __init__(self, names_to_ids: dict[str, str]):
        # names grouped by their first word, so find() only tries names that could start at a given word
        self.by_first = defaultdict(list)
        for name, company in names_to_ids.items():
            w = tuple(words(name))
            if len(w) >= 2 and len("".join(w)) >= 8:
                self.by_first[w[0]].append((w, company))

    def find(self, text: str) -> set[str]:
        t = words(text)
        hits = set()
        for i, first in enumerate(t):
            for w, company in self.by_first.get(first, ()):
                if tuple(t[i:i + len(w)]) == w:
                    hits.add(company)
        return hits
