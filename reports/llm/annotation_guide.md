# Annotation guide: red flags in the auditor's report and CARO

Used for the gold set (labelled by a second LLM in two independent passes, spot-checked by hand) and as the
instructions for the LLM extraction. One record per annual report: the **standalone** Independent
Auditor's Report on the company's financial statements, and its CARO annexure ("Annexure A" or "B",
the Companies (Auditor's Report) Order, 2016 or 2020). The consolidated report is ignored.

Every flag is **yes**, **no** or **not found** (the section could not be found or read), and every
**yes** needs an exact quote from the report, short (one sentence or a table row), copied character
for character, so it can be checked by string match.

## The auditor's report

| Flag | Yes when | Typical words |
|---|---|---|
| `opinion` (value, not yes/no) | `unmodified`, `qualified`, `adverse` or `disclaimer`, from the opinion heading | "Qualified Opinion", "Basis for Disclaimer of Opinion", "Adverse Opinion" |
| `going_concern` | the auditor reports a **material uncertainty related to going concern**, in its own section, in an emphasis of matter, or as a basis for qualification | "Material Uncertainty Related to Going Concern", "may cast significant doubt on the Company's ability to continue as a going concern" |
| `emphasis_of_matter` | there is an "Emphasis of Matter" paragraph on any topic | "Emphasis of Matter", "We draw attention to Note" |
| `kam_recoverability` | a key audit matter is about recovering loans, receivables or investments, or about impairment | "recoverability of trade receivables", "impairment of investments in subsidiaries", "expected credit loss" |

Not yes: the standard sentences every report has. "Management is responsible for assessing the
Company's ability to continue as a going concern" and "prepared on a going concern basis" are
boilerplate. Only a stated doubt counts.

## CARO (the annexure)

Clause numbers are CARO 2020's; CARO 2016 used different numbers for the same items.

| Flag | Clause (2020 / 2016) | Yes when |
|---|---|---|
| `statutory_dues_unpaid` | (vii)(a) / (vii)(a) | undisputed statutory dues (PF, ESI, income tax, GST...) were outstanding for more than six months at the year end |
| `default_on_loans` | (ix)(a) / (viii) | the company **has defaulted** on repaying loans or interest to lenders |
| `wilful_defaulter` | (ix)(b) / — | the company was declared a wilful defaulter by a bank or lender |
| `short_term_for_long_term` | (ix)(d) / — | funds raised on short-term basis were used for long-term purposes |
| `fraud_reported` | (xi)(a) / (x) | a fraud by the company or on the company was noticed or reported during the year |
| `cash_losses` | (xvii) / — | cash losses in the year or the year before |
| `auditor_resigned` | (xviii) / — | the statutory auditors resigned during the year |
| `uncertainty_meeting_liabilities` | (xix) / — | the auditor says a material uncertainty exists about the company meeting liabilities due within a year |

### Which CARO applies

The report names its Order. Flags whose clause does not exist in that version are **n/a**, not "no":

| Flag | CARO 2015 (years to March 2016) | CARO 2016 (to March 2021) | CARO 2020 (from March 2022) |
|---|---|---|---|
| `statutory_dues_unpaid` | (vii) | (vii)(a) | (vii)(a) |
| `default_on_loans` | (ix) | (viii) | (ix)(a) |
| `wilful_defaulter` | n/a | n/a | (ix)(b) |
| `short_term_for_long_term` | n/a | n/a | (ix)(d) |
| `fraud_reported` | (xii) | (x) | (xi)(a) |
| `cash_losses` | (viii) | n/a | (xvii) |
| `auditor_resigned` | n/a | n/a | (xviii) |
| `uncertainty_meeting_liabilities` | n/a | n/a | (xix) |

Key audit matters are required only from the year to March 2019 (SA 701); before that,
`kam_recoverability` is n/a.

## What the text includes

The text is the standalone auditor's report and its annexures as cut out of the annual report
(notebook 10), whole except for the annexure on internal financial controls when it comes last
(`indiaew.llm_text`). Opinions on internal financial controls are therefore not labelled.

## Hard cases (decided while labelling and resolving the two passes)

- **Opinion** follows the opinion heading. A heading "Qualified Opinion" counts as qualified even
  when no basis is given; a stray "qualified opinion" in a standard sentence under a plain "Opinion"
  heading does not.
- **Emphasis of matter** needs that heading or the "without qualifying our opinion, we draw
  attention" form. An "Other Matter" paragraph about the audit itself (another auditor's work,
  comparatives audited by someone else) is not one. One that draws attention to a note in the
  financial statements and says the opinion is not modified is an emphasis of matter under SA 706,
  whatever its heading. A basis for qualification or disclaimer is never one. (Changed on 26 Dec 2026
  after the spot-check, for one report, the only such case in the 200. Until then this
  said an "Other Matter" paragraph never counts, and the full extraction run used that wording.)
- **Going concern** needs a stated doubt ("material uncertainty", "significant doubt", "adversely
  affected the going concern assumption"). An emphasis on losses or a deficit where the auditor
  states no doubt is "no".
- **KAM recoverability** covers receivables and expected credit loss, loans, investments (including
  the valuation of unquoted investments in group companies), and impairment of assets
  (cash-generating units, financial assets, claims under litigation). It does
  not cover inventory valuation or obsolescence, revenue, provisions and litigation, or tax.
  Only a matter described in the KAM section counts. A KAM section that names nothing of its own and
  only points back to the basis for qualification ("apart from the matter described in the Basis for
  Qualified Opinion section, we have determined no other key audit matters") is "no": the
  qualification is already caught by `opinion`.
- **Statutory dues** needs arrears over six months at the year end. "Not regular in depositing" or
  "delays" without such arrears is "no".
- **Default** is "yes" when CARO says the company defaulted or "delayed" repaying lenders, or when
  the report states a default anywhere. Loans restructured, or a COVID moratorium, reported as no
  default are "no". A company with no borrowings is "no".
- **Wilful defaulter** under CARO 2015/2016 (no clause) is "yes" when the report states a lender
  declared the company a wilful defaulter, otherwise "n/a".
- **Banks** have no CARO (the Order does not apply to them): `caro` is "not found" and the CARO
  flags are "n/a".
- **Missing text**: when the cut-out section is only the controls annexure, or stops early, what is
  not there is "not found". A CARO that names the 2015 Order but has no cash-loss clause is "no".
  When only part of the CARO survives, its clause layout can still show the Order (a clause (xvi) on
  RBI registration exists only from 2016; clause (xx) on CSR only in 2020): `caro` is that Order, its
  clauses that were cut off are "not found", and flags it has no clause for are "n/a".
  A KAM section that is cut off part-way makes `kam_recoverability` "not found", unless a KAM that
  is still visible already makes it "yes".

## What may be used for prediction

`default_on_loans` and `wilful_defaulter` report a default that has **already happened**: the credit
event is under way. They are labelled, so the extraction can be checked, but never used as a feature
(the same rule as Stage 1's symptom filings). Everything else may be used, dated by the day the
annual report was published.
