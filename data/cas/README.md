# CAS Loss Reserving Database: motor lines

These files are unmodified copies of the data published by the Casualty Actuarial Society (CAS) on its page
[Loss Reserving Data Pulled from NAIC Schedule P](https://www.casact.org/publications-research/research/research-resources/loss-reserving-data-pulled-naic-schedule-p).
They are kept here so that the examples of the book (Section 3.5) still run if the CAS page moves or the files are withdrawn. Read them with `src/gicas.py`, which uses these copies first and falls back to the CAS web page.

| File | Line of business | Accident years | Original address (downloaded 10 December 2026) | SHA-256 |
|---|---|---|---|---|
| `ppauto_pos.csv` | Private passenger auto liability/medical | 1988–1997 | <https://www.casact.org/sites/default/files/2021-04/ppauto_pos.csv> | `d8d06ffb…59536ec9` |
| `comauto_pos.csv` | Commercial auto/truck liability/medical | 1988–1997 | <https://www.casact.org/sites/default/files/2021-04/comauto_pos.csv> | `568a16c6…3c009e0b` |
| `ppauto_pos_98-07.csv` | Private passenger auto liability/medical | 1998–2007 | <https://www.casact.org/sites/default/files/2026-03/ppauto_pos98-07%20%281%29.csv> | `6e838f1e…798d96` |
| `comauto_pos_98-07.csv` | Commercial auto/truck liability/medical | 1998–2007 | <https://www.casact.org/sites/default/files/2026-03/comauto_pos_98-07.csv> | `5012bd4c…afe1` |

The full SHA-256 values are checked by `tests/test_gicas.py`.

## Acknowledgement

The data for accident years 1988–1997 were compiled by Glenn G. Meyers and Peng Shi (2011). The data for accident years 1998–2007 were compiled for the CAS by S&P Global Market Intelligence. As the CAS page asks, anyone who uses these data sets should acknowledge in resulting publications that they accessed the files from the CAS web page as compiled for the CAS by S&P.

## Content

Each row is one company (`GRCODE`, `GRNAME`), accident year and development lag (1 to 10). Amounts are in thousands of dollars, net of reinsurance, from NAIC Schedule P:

| Column (1988–1997 / 1998–2007) | Meaning |
|---|---|
| `IncurLoss_*` / `IncurredLosses` | Incurred losses and allocated expenses, including bulk and IBNR reserves (Part 2) |
| `CumPaidLoss_*` / `CumPaidLoss` | Cumulative paid losses and allocated expenses (Part 3) |
| `BulkLoss_*` / `BulkLoss` | Bulk and IBNR reserves (Part 4) |
| `EarnedPremDIR_*`, `EarnedPremCeded_*`, `EarnedPremNet_*` | Earned premium: direct and assumed, ceded, net (Part 1) |
| `Single` | 1 for a single entity, 0 for a group |
| `PostedReserve97_*` / `PostedReserves2007` | Reserves posted in the annual statement of the valuation year |

The suffix `_B` marks private passenger auto and `_C` commercial auto in the first edition. Rows with a development year after the valuation year (1997 or 2007) are the later outcomes, the lower triangle used to test projections.
