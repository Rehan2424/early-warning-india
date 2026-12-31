"""The gold set for the LLM stage: labelled by a second LLM in two passes, spot-checked by hand.

    python scripts/gold.py select                 # draw the 200 reports (fixed seed)
    python scripts/gold.py show PASS START N      # print reports START..START+N-1 in that pass's order
    python scripts/gold.py add PASS FILE.jsonl    # check labels against the guide and append them
    python scripts/gold.py agree                  # agreement between the passes, and the disagreements
    python scripts/gold.py spotcheck              # 30 random reports with their labels, to check by hand

Labels follow reports/llm/annotation_guide.md. Every "yes", and every modified opinion, needs a quote
from the report. `add` checks each quote really is in the text (exact match, whitespace squeezed).
"""
import json
import random
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from indiaew.llm_text import compact  # noqa: E402

SECTIONS = ROOT / "data" / "interim" / "annual_reports"
GOLD = ROOT / "data" / "manual" / "gold"
FLAGS = ["going_concern", "emphasis_of_matter", "kam_recoverability", "statutory_dues_unpaid", "default_on_loans",
         "wilful_defaulter", "short_term_for_long_term", "fraud_reported", "cash_losses", "auditor_resigned",
         "uncertainty_meeting_liabilities"]
FLAG_VALUES = {"yes", "no", "n/a", "not found"}
OPINIONS = {"unmodified", "qualified", "adverse", "disclaimer", "not found"}
CARO_VERSIONS = {"2015", "2016", "2020", "not found"}


def text_of(report_id: str) -> str:
    return compact(json.loads((SECTIONS / f"{report_id}.json").read_text(encoding="utf-8"))["text"])


def selection() -> list[str]:
    return pd.read_csv(GOLD / "selection.csv")["report_id"].tolist()


def order(pass_no: int) -> list[str]:
    ids = selection()
    if pass_no == 2:  # the second pass reads in a different order
        random.Random(2).shuffle(ids)
    return ids


def select(n: int = 200, seed: int = 11) -> None:
    sample = pd.read_parquet(ROOT / "data" / "processed" / "llm_sample.parquet")
    ok = sample[sample["status"].eq("ok")]
    # about a third cases, the rest controls; fixed seed so the draw never changes
    cases = ok[ok["role"].eq("case")].sample(round(n * 0.35), random_state=seed)
    controls = ok[ok["role"].eq("control")].sample(n - len(cases), random_state=seed)
    chosen = pd.concat([cases, controls]).sample(frac=1, random_state=seed)
    GOLD.mkdir(parents=True, exist_ok=True)
    chosen[["report_id", "role", "fy_end"]].to_csv(GOLD / "selection.csv", index=False)
    print(f"selected {len(chosen)}: {len(cases)} cases, {len(controls)} controls")


def show(pass_no: int, start: int, n: int) -> None:
    for i, rid in enumerate(order(pass_no)[start:start + n], start):
        text = text_of(rid)
        print(f"\n===== [{i}] {rid} ({len(text.split()):,} words) =====\n{text}")


def check(label: dict) -> list[str]:
    """Everything wrong with one label, as a list of messages. Empty means it's fine."""
    problems = []
    rid = label.get("report_id")
    if rid not in set(selection()):
        return [f"{rid}: not in the selection"]
    text = " ".join(text_of(rid).split())
    if label.get("opinion") not in OPINIONS:
        problems.append(f"{rid}: opinion {label.get('opinion')!r}")
    if label.get("caro") not in CARO_VERSIONS:
        problems.append(f"{rid}: caro {label.get('caro')!r}")
    quotes = label.get("quotes", {})
    for f in FLAGS:
        if label.get(f) not in FLAG_VALUES:
            problems.append(f"{rid}: {f} = {label.get(f)!r}")
        elif label[f] == "yes" and not quotes.get(f):
            problems.append(f"{rid}: {f} is yes without a quote")
    if label.get("opinion") in {"qualified", "adverse", "disclaimer"} and not quotes.get("opinion"):
        problems.append(f"{rid}: modified opinion without a quote")
    # a quote has to be in the report word for word (whitespace aside), so it can't be made up
    for f, q in quotes.items():
        if " ".join(str(q).split()) not in text:
            problems.append(f"{rid}: quote for {f} not found in the text: {q[:80]!r}")
    return problems


def add(pass_no: int, file: str) -> None:
    labels = [json.loads(line) for line in Path(file).read_text(encoding="utf-8").splitlines() if line.strip()]
    problems = [p for lab in labels for p in check(lab)]
    if problems:
        print("not added:\n  " + "\n  ".join(problems))
        sys.exit(1)
    out = GOLD / f"pass{pass_no}.jsonl"
    done = {json.loads(line)["report_id"] for line in out.read_text(encoding="utf-8").splitlines()} if out.exists() else set()
    new = [lab for lab in labels if lab["report_id"] not in done]  # so adding the same file twice is harmless
    with out.open("a", encoding="utf-8") as f:
        for lab in new:
            f.write(json.dumps(lab, ensure_ascii=False) + "\n")
    print(f"pass {pass_no}: added {len(new)}, now {len(done) + len(new)} of {len(selection())}")


def read_pass(pass_no: int) -> pd.DataFrame:
    rows = [json.loads(line) for line in (GOLD / f"pass{pass_no}.jsonl").read_text(encoding="utf-8").splitlines()]
    return pd.DataFrame(rows).set_index("report_id")


def kappa(a: pd.Series, b: pd.Series) -> float:
    """Cohen's kappa: how much the two passes agree beyond what chance alone would give."""
    cats = sorted(set(a) | set(b))
    observed = (a == b).mean()
    expected = sum((a == c).mean() * (b == c).mean() for c in cats)
    return (observed - expected) / (1 - expected) if expected < 1 else 1.0


def agree() -> None:
    p1, p2 = read_pass(1), read_pass(2)
    both = p1.index.intersection(p2.index)
    rows = []
    for f in ["opinion", "caro"] + FLAGS:
        a, b = p1.loc[both, f], p2.loc[both, f]
        rows.append({"label": f, "reports": len(both), "agreement": (a == b).mean(), "kappa": kappa(a, b),
                     "yes in pass 1": (a == "yes").sum() if f in FLAGS else None, "disagreements": int((a != b).sum())})
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    for f in ["opinion", "caro"] + FLAGS:
        diff = both[p1.loc[both, f] != p2.loc[both, f]]
        for rid in diff:
            print(f"  {rid}: {f}: pass 1 {p1.at[rid, f]!r}, pass 2 {p2.at[rid, f]!r}")


def spotcheck(n: int = 30) -> None:
    final = read_pass(3) if (GOLD / "pass3.jsonl").exists() else read_pass(1)  # pass 3: final labels, disagreements resolved
    pick = final.sample(n, random_state=30).reset_index()
    cols = ["report_id", "opinion", "caro"] + FLAGS
    pick["quotes"] = pick["quotes"].map(lambda q: " | ".join(f"{k}: {v}" for k, v in q.items()))
    out = ROOT / "reports" / "llm" / "spot_check.csv"
    pick[cols + ["quotes"]].to_csv(out, index=False)
    print(f"wrote {out} ({n} reports)")


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    {"select": lambda: select(), "show": lambda: show(int(args[0]), int(args[1]), int(args[2])),
     "add": lambda: add(int(args[0]), args[1]), "agree": agree, "spotcheck": spotcheck}[cmd]()
