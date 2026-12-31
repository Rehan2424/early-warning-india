"""LLM extraction of the auditor's-report red flags, on Kaggle's free GPUs.

    python scripts/llm_extract.py prepare            # write the reports, prompt and JSON schema for Kaggle
    python scripts/llm_extract.py push-data          # upload them as a private Kaggle dataset (new version if it exists)
    python scripts/llm_extract.py push-kernel dev    # run the model on the 40 tuning reports ("all" = every report)
    python scripts/llm_extract.py status             # is the Kaggle run finished?
    python scripts/llm_extract.py fetch              # download its outputs to data/interim/llm_extract/out/
    python scripts/llm_extract.py score dev          # compare with the gold set (dev, test or gold)
    python scripts/llm_extract.py export             # write the frozen full run to data/processed/llm_flags.parquet

The model gets the annotation guide as its instructions, the same rules the gold set was labelled
with. The gold set is split once (data/manual/gold/split.csv): 40 reports to tune the prompt on,
160 held back and scored only at the end, so the reported accuracy isn't tuned to the test.

Kaggle runs under the account named in KAGGLE_USERNAME, logged in the usual way for the kaggle
command-line tool. The dataset and the notebook are private. No paid API is used.
"""
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import gold  # noqa: E402

WORK = ROOT / "data" / "interim" / "llm_extract"
USER = os.environ.get("KAGGLE_USERNAME", "your-kaggle-name")
DATASET = f"{USER}/iew-auditor-reports"
KERNEL = f"{USER}/iew-llm-extract"
FIELDS = ["opinion", "caro"] + gold.FLAGS

RUN = {  # what the Kaggle run uses; changed only on the dev set
    "model": "Qwen/Qwen3-14B-AWQ",
    # transformers 4.54 and later clash with vLLM 0.9.2 (both register "aimv2"), so it is pinned too
    "vllm": "vllm==0.9.2 transformers==4.53.3",
    "max_model_len": 32768,
    "max_tokens": 8000,  # room to think first; plain answers took at most ~1,000
    "chunk": 64,
    "guided": True,
    "thinking": True,  # dev run 3: Qwen3 reasons before answering (runs 1 and 2 answered straight away)
}


def kaggle(*args: str) -> str:
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")  # UTF-8 files too: the kernel log it saves has progress-bar characters
    exe = shutil.which("kaggle") or "kaggle"
    # the tool prints progress bars; read its output as UTF-8 or Windows chokes on them
    res = subprocess.run([str(exe), *args], capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    out = "\n".join(line for line in ((res.stdout or "") + (res.stderr or "")).splitlines() if "outdated" not in line)
    if res.returncode:
        raise SystemExit(out)
    return out


def prompt_text() -> str:
    guide = (ROOT / "reports" / "llm" / "annotation_guide.md").read_text(encoding="utf-8")
    guide = guide.split("## What may be used for prediction")[0].strip()
    return f"""You read the auditor's report of an Indian listed company and fill in a fixed set of red flags.
Follow this guide exactly. It is the same guide the checked labels were made with.

{guide}

## What to return

One JSON object with these keys, in this order: {", ".join(FIELDS)}.
Each key maps to an object {{"quote": ..., "value": ...}}.

- "quote": the sentence or table row from the text that decides the value, copied exactly, character
  for character (keep its spelling mistakes and odd spacing), at most about 40 words. Every "yes" and
  every modified opinion must have one. For a "no", quote the sentence that shows it if there is one.
  For "n/a" and "not found" use "".
- "value": for opinion one of unmodified, qualified, adverse, disclaimer, not found. For caro one of
  2015, 2016, 2020, not found. For every other key one of yes, no, n/a, not found.

Decide each value by the guide's rules, not by how worrying the report sounds. Use the financial year
given to decide which CARO applies and whether key audit matters exist (from the year to March 2019).

## Traps

- Read every CARO sentence to its end. "has not defaulted ... except as under", "no undisputed dues
  were in arrears ... except an amount of", "no fraud by the Company ... although there were some
  instances of fraud on the Company" all mean **yes**: the exception is the finding.
- The table of dues "not deposited on account of any dispute" (clause (vii)(b)) is about disputed
  dues and never makes `statutory_dues_unpaid` yes, however large the amounts.
- A key audit matter about tax is not `kam_recoverability`, even when it says "recoverability":
  deferred tax assets, MAT credit, uncertain tax positions. Nor are capitalised development costs.
- "not found" is only for text that is missing (it stops early or skips the section). A complete
  report from the year to March 2019 or later with no Key Audit Matters section is "no"; a report
  with no Emphasis of Matter paragraph is "no".
"""


def schema() -> dict:
    values = {"opinion": sorted(gold.OPINIONS), "caro": sorted(gold.CARO_VERSIONS)}
    props = {f: {"type": "object", "properties": {"quote": {"type": "string"},
                                                  "value": {"enum": values.get(f, sorted(gold.FLAG_VALUES))}},
                 "required": ["quote", "value"], "additionalProperties": False} for f in FIELDS}
    return {"type": "object", "properties": props, "required": FIELDS, "additionalProperties": False}


def prepare() -> None:
    sample = pd.read_parquet(ROOT / "data" / "processed" / "llm_sample.parquet")
    ok = sample[sample["status"].eq("ok")]
    data = WORK / "dataset"
    data.mkdir(parents=True, exist_ok=True)
    with open(data / "reports.jsonl", "w", encoding="utf-8") as f:
        for r in ok.itertuples():
            f.write(json.dumps({"report_id": r.report_id, "fy_end": str(r.fy_end)[:10], "text": gold.text_of(r.report_id)},
                               ensure_ascii=False) + "\n")
    (data / "prompt.md").write_text(prompt_text(), encoding="utf-8")
    (data / "schema.json").write_text(json.dumps(schema(), indent=1), encoding="utf-8")
    meta = {"title": "iew-auditor-reports", "id": DATASET, "licenses": [{"name": "other"}]}
    (data / "dataset-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"wrote {len(ok)} reports, the prompt ({len(prompt_text().split())} words) and the schema to {data}")


def push_data() -> None:
    try:
        print(kaggle("datasets", "version", "-p", str(WORK / "dataset"), "-m", "update"))
    except SystemExit:  # first time: create it (private is the default)
        print(kaggle("datasets", "create", "-p", str(WORK / "dataset")))


def push_kernel(subset: str) -> None:
    split = pd.read_csv(ROOT / "data" / "manual" / "gold" / "split.csv")
    ids = [] if subset == "all" else split.loc[split["split"].eq(subset), "report_id"].tolist()
    if subset not in ("all", "dev"):
        raise SystemExit("run the model on dev while tuning, then on all; the test set is only scored")
    kdir = WORK / "kernel"
    kdir.mkdir(parents=True, exist_ok=True)
    # repr, not json.dumps: the line is Python, and JSON's true/false aren't (that broke the first run)
    code = f"CONFIG = {dict(RUN, ids=ids)!r}\n\n" + (ROOT / "kaggle" / "extract_kernel.py").read_text(encoding="utf-8")
    (kdir / "iew-llm-extract.py").write_text(code, encoding="utf-8")
    meta = {"id": KERNEL, "title": "iew-llm-extract", "code_file": "iew-llm-extract.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
            "dataset_sources": [DATASET], "kernel_sources": [], "competition_sources": [],
            "machine_shape": "NvidiaTeslaT4"}
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(kaggle("kernels", "push", "-p", str(kdir)))


def parse(raw: str) -> dict | None:
    raw = raw.split("</think>")[-1]  # in thinking mode the answer comes after the thinking
    # strict=False: quotes copied from garbled PDF text can carry raw control characters, which
    # plain JSON refuses (2 of the 559 answers on the full run)
    try:
        return json.loads(raw, strict=False)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, re.S)  # a stray word before or after the object
        try:
            return json.loads(m.group(0), strict=False) if m else None
        except json.JSONDecodeError:
            return None


def norm(s: str) -> str:
    """Whitespace squeezed and curly quotes made straight, for checking a quote is really in the text."""
    s = s.translate(str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "`": "'"}))
    return re.sub(r"\s+", " ", s).strip().lower()


# Flags the earlier Orders have no clause for (the guide's version table). A wilful default is the
# exception: the guide counts one stated anywhere in the report, whatever the Order.
NO_CLAUSE = {"2015": {"wilful_defaulter", "short_term_for_long_term", "auditor_resigned", "uncertainty_meeting_liabilities"},
             "2016": {"wilful_defaulter", "short_term_for_long_term", "cash_losses", "auditor_resigned",
                      "uncertainty_meeting_liabilities"}}


def apply_rules(v: dict, fy_end: str) -> dict:
    """The guide's rules that turn on the calendar and the law, not on reading the text.

    The model reads the text; it is poor at "this Order has no such clause, so n/a" (on the first dev
    run it said "no" or "not found" instead almost every time), and those answers follow from the
    year and the Order alone, so code gives them. Scores are reported with and without this step.
    """
    v = dict(v)
    # CARO 2020 covers years from March 2022 on, the older Orders the years before; a report can name
    # the wrong one by mistake (one report in the sample does), but the clauses follow the law
    if v["caro"] == "2020" and fy_end < "2022-03-31":
        v["caro"] = "2016"
    if v["caro"] in ("2015", "2016") and fy_end >= "2022-03-31":
        v["caro"] = "2020"
    for f in NO_CLAUSE.get(v["caro"], ()):
        if not (f == "wilful_defaulter" and v[f] == "yes"):
            v[f] = "n/a"
    if fy_end < "2019-03-31":  # key audit matters start with the year to March 2019 (SA 701)
        v["kam_recoverability"] = "n/a"
    return v


def quote_found(quote: str, text: str) -> bool:
    """Is the quote really in the (normalised) text?

    A quote shortened with "..." counts when every piece of it is in the text, in order; anything
    reworded, stitched together or with OCR errors tidied up does not.
    """
    pieces = [p.strip() for p in re.split(r"\.{3}|…", norm(quote)) if p.strip()]
    at = 0
    for piece in pieces:
        at = text.find(piece, at)
        if at < 0:
            return False
        at += len(piece)
    return bool(pieces)


def load_outputs(run: str = "out") -> pd.DataFrame:
    sel = pd.read_csv(ROOT / "data" / "manual" / "gold" / "selection.csv").set_index("report_id")["fy_end"]
    years = {json.loads(line)["report_id"]: json.loads(line)["fy_end"]
             for line in (WORK / "dataset" / "reports.jsonl").read_text(encoding="utf-8").splitlines()}
    rows = []
    for line in (WORK / run / "outputs.jsonl").read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        got = parse(rec["raw"]) or {}
        text = norm(gold.text_of(rec["report_id"]))
        row = {"report_id": rec["report_id"], "parsed": bool(got), "finish": rec["finish"]}
        model = {f: str((got.get(f) or {}).get("value", "missing")) for f in FIELDS}
        ruled = apply_rules(model, str(sel.get(rec["report_id"], years.get(rec["report_id"], "")))[:10])
        for f in FIELDS:
            quote = str((got.get(f) or {}).get("quote", ""))
            row[f + "_model"] = model[f]  # what the model said
            row[f] = ruled[f]             # after the rules: the answer that is used and scored
            row[f + "_quote_ok"] = quote_found(quote, text)
        rows.append(row)
    return pd.DataFrame(rows).set_index("report_id")


def export(run: str = "out_all_run1") -> None:
    """Write the frozen full run's answers (after the rules) to data/processed for notebook 11."""
    out = load_outputs(run)
    path = ROOT / "data" / "processed" / "llm_flags.parquet"
    out.reset_index().to_parquet(path, index=False)
    print(f"wrote {path}: {len(out)} reports from {run}")


def score(subset: str) -> None:
    out = load_outputs()
    final = gold.read_pass(3)
    split = pd.read_csv(ROOT / "data" / "manual" / "gold" / "split.csv").set_index("report_id")["split"]
    ids = [r for r in out.index if r in final.index and (subset == "gold" or split.get(r) == subset)]
    o, g = out.loc[ids], final.loc[ids]
    print(f"{len(ids)} gold reports scored ({subset}); {int((~o['parsed']).sum())} outputs could not be read")
    rows = []
    for f in FIELDS:
        hit = o[f] == g[f]
        row = {"field": f, "model alone": round((o[f + "_model"] == g[f]).mean(), 3),
               "with rules": round(hit.mean(), 3), "wrong": int((~hit).sum())}
        if f in gold.FLAGS:
            said, true = o[f].eq("yes"), g[f].eq("yes")
            row.update({"gold yes": int(true.sum()), "model yes": int(said.sum()), "both yes": int((said & true).sum()),
                        "yes with checked quote": int((said & o[f + "_quote_ok"]).sum())})
        rows.append(row)
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nwhere the model and the gold set differ:")
    for f in FIELDS:
        for rid in o.index[o[f] != g[f]]:
            print(f"  {rid}: {f}: model {o.at[rid, f]!r}, gold {g.at[rid, f]!r}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # the kaggle tool's progress bars aren't cp1252
    cmd, *args = sys.argv[1:]
    {"prepare": prepare, "push-data": push_data, "push-kernel": lambda: push_kernel(args[0]),
     "status": lambda: print(kaggle("kernels", "status", KERNEL)),
     "fetch": lambda: print(kaggle("kernels", "output", KERNEL, "-p", str(WORK / "out"), "-o")),
     "score": lambda: score(args[0]), "export": lambda: export(*args)}[cmd]()
