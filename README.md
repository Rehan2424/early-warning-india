# Early warning of corporate collapse in India

[![tests](https://github.com/Rehan2424/early-warning-india/actions/workflows/tests.yml/badge.svg)](https://github.com/Rehan2424/early-warning-india/actions/workflows/tests.yml)

Which public signals come before Indian listed companies collapse, and how early?

**[Project page](https://rehan2424.github.io/early-warning-india/)** · **[Paper (PDF, 7 pages)](docs/paper.pdf)**

A point-in-time study of collapses at Indian listed companies from 2017 to 2026: insolvency admissions, payment
defaults and D ratings. It tests how early each kind of public signal warned: share prices, exchange filings,
financial figures, and red flags in the auditor's report read by an open-weight LLM. Every input carries the date
it became public, so each test uses only what an investor or lender could have known at the time.

This repository has the method's code, its tests, the LLM pipeline and the write-up. The data is not included
(see [Data](#data)).

## Results

![Share of insolvencies ranked among the riskiest 5% in the year before](reports/figures/08_caught_in_top5.png)

- **Prices carry most of the warning.** Scored rolling out of sample, the models put **52–61% of insolvencies**
  (the median and the best of 15 model and feature combinations) among the riskiest 5% of live companies at least
  once in the year before. A random ranking catches 14%. Exchange filings and financial figures added nothing
  clearly measurable on top of prices.
- **Most flags are false alarms**, as expected for a rare event: about 1 in 19 company-quarters in the riskiest 5%
  is followed by an insolvency within a year, 8 times the base rate of 0.66%.
- **An open-weight LLM reads auditor's reports well.** Qwen3-14B (4-bit AWQ on vLLM, guided JSON output) on two
  free Kaggle T4 GPUs filled in 13 fields for each of 559 reports: the opinion, the CARO version and 11 red flags.
  Tuned on 40 reports, frozen, then scored once on 160 held-out reports: **94.1% of 2,080 labels right** (97.1%
  where the report's text was cut out cleanly).
- **Its red flags add to prices.** In a matched case-control test, adding the red-flag count to prices and filed
  signals raised matched concordance from **0.74 to 0.84** (+0.098, 95% interval +0.045 to +0.153). Much of this is
  the auditor recording a default that has already happened.
- **Famous collapses are often sudden.** Of DHFL, IL&FS Transportation, Jet Airways, Videocon, Coffee Day and
  Gensol, four gave no public warning before their first credit event.

![Matched concordance of the red flags against prices and filed signals](reports/figures/11_matched_test.png)

Intervals, the second set-up, the weak spots and what did not work are in the [paper](docs/paper.pdf).

## Method

- **Sources:** daily prices for 6,490 companies, 1.62 million exchange filings, 2,473 insolvency notices (IBBI) and
  631 SEBI orders, each dated by when it became public.
- **Live companies only:** a company-quarter counts if the shares traded on at least half the market days of the
  past year, with a median turnover of at least Rs 1 lakh a day. Admissions withdrawn, set aside or stayed within a
  year don't count as collapses.
- **Rolling out of sample:** the model for year Y trains on quarter-ends up to December Y−2, so no label from the
  test year leaks into training.
- **Models:** logistic regression, LightGBM and a discrete-time hazard model (Shumway 2001), against baselines:
  the price drawdown, Merton's distance to default, Altman Z'', Beneish M and the audit opinion.
- **Scoring:** PR-AUC, the share of collapses caught in the riskiest 5%, precision and calibration, with 95%
  intervals from a bootstrap of 500 draws that resamples business groups together.
- **Gold set for the LLM:** 200 reports labelled by a second LLM in two independent passes (agreement 98.5–100% per
  field) and spot-checked by hand (1 error in 98 labels). Split before any model run: 40 to tune, 160 held out.

## What's here

| Path | What |
|---|---|
| `src/indiaew/features.py` | Point-in-time features: every function sees only records dated on or before the prediction date |
| `src/indiaew/models.py` | The models and the rolling out-of-sample loop |
| `src/indiaew/evaluate.py` | Scoring a ranking: PR-AUC, share caught, warning time, calibration, group bootstrap |
| `src/indiaew/baselines.py` | Merton distance to default, Altman Z'', Beneish M |
| `src/indiaew/matched.py` | The matched case-control test: matched concordance and conditional logit |
| `src/indiaew/annual_reports.py`, `pdftext.py`, `llm_text.py` | Finding the auditor's report and CARO annexure inside an annual-report PDF |
| `src/indiaew/names.py`, `textmatch.py` | Matching company names written many ways |
| `tests/` | 68 tests on synthetic data, including point-in-time checks: features at a date must not change when everything after it is deleted |
| `kaggle/extract_kernel.py` | The LLM run: Qwen3-14B on vLLM, two T4 GPUs |
| `scripts/llm_extract.py` | Prompt from the guide, JSON schema, the rules step, and scoring against the gold set |
| `scripts/gold.py` | Gold-set tool: draws the sample, checks every quote is in the text, agreement between passes |
| `reports/llm/annotation_guide.md` | The labelling rules, which are also the model's instructions |
| `notebooks/src/` | The analysis behind the paper: benchmark (08), matched test (11), review checks (13) |
| `reports/figures/` | Aggregate figures |
| `docs/` | The project page and the paper |

## Data

Not included. Prices, filings, financial results and annual reports come from NSE and BSE, whose terms of use
don't allow their data to be redistributed, so the datasets, the scripts that collected them and the executed
notebooks are not published. The modules here work on any panel of the same shape, and the tests use synthetic
data only.

## Running the tests

```bash
python -m venv .venv
.venv\Scripts\activate             # Windows; on Linux or macOS: source .venv/bin/activate
pip install -r requirements.txt
pytest                             # 3 tests check the built panel and skip without it
ruff check .
```

CI runs the same on Linux and Windows.

## Related work

- Shumway (2001), *Journal of Business*: the discrete-time hazard model.
- Gupta (2014), FORE working paper: audit quality and the audit report as predictors of D-rated defaults.
- Gupta (2023), *Investment Management and Financial Innovations*: MD&A text in bankruptcy prediction.
- Bagai (2022), ISB Executive Fellow dissertation: an early-warning framework for Indian corporate defaults.
- Dutta and Hait (2024), RBI Occasional Papers: gradient boosting on listed firms' financial ratios.
- Aggarwal, Singh and Thomas (2023), *Economic Modelling*: distance to default leads Indian rating downgrades.
- Matin et al. (2019), *Expert Systems with Applications*: annual-report text improves distress prediction.

## License

Code: MIT, see [LICENSE](LICENSE). Paper and figures: © 2026 Rehan Chouhan.

Rehan Chouhan · IIT Roorkee
