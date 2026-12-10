"""Chapter 3: real triangles from the CAS Loss Reserving Database (motor lines).

The CSV files in data/cas/ are copies of the files published by the Casualty Actuarial
Society on its page "Loss Reserving Data Pulled from NAIC Schedule P", kept with the book's
code so that the examples still run if the CAS page moves or the files are withdrawn:

    ppauto_pos.csv         private passenger auto, accident years 1988-1997
    comauto_pos.csv        commercial auto,        accident years 1988-1997
    ppauto_pos_98-07.csv   private passenger auto, accident years 1998-2007
    comauto_pos_98-07.csv  commercial auto,        accident years 1998-2007

Source: Meyers, G. and Shi, P. (2011), and the edition compiled for the CAS by S&P Global
Market Intelligence. Users of the data should acknowledge that it was accessed from the CAS
web page as compiled for the CAS by S&P.

Each file has one row per company, accident year and development lag (1 to 10), with the
full square: rows with DevelopmentYear after the last calendar year of the edition are the
later outcomes (the lower triangle). Amounts are in thousands of dollars, net of reinsurance.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

CAS_PAGE = ("https://www.casact.org/publications-research/research/research-resources/"
            "loss-reserving-data-pulled-naic-schedule-p")
GITHUB_RAW = ("https://raw.githubusercontent.com/fxcarttanneur/non-life-actuarial-math-code/"
              "main/data/cas/")

# file name, original CAS address, last calendar year of the upper triangle
FILES = {
    ("ppauto", "1988-1997"): ("ppauto_pos.csv",
                              "https://www.casact.org/sites/default/files/2021-04/ppauto_pos.csv", 1997),
    ("comauto", "1988-1997"): ("comauto_pos.csv",
                               "https://www.casact.org/sites/default/files/2021-04/comauto_pos.csv", 1997),
    ("ppauto", "1998-2007"): ("ppauto_pos_98-07.csv",
                              "https://www.casact.org/sites/default/files/2026-03/ppauto_pos98-07%20%281%29.csv", 2007),
    ("comauto", "1998-2007"): ("comauto_pos_98-07.csv",
                               "https://www.casact.org/sites/default/files/2026-03/comauto_pos_98-07.csv", 2007),
}

# the two editions name the same columns differently; map both to one set of names
COLUMNS = {
    "IncurLoss": "incurred", "IncurredLosses": "incurred",
    "CumPaidLoss": "paid", "BulkLoss": "bulk_ibnr",
    "EarnedPremDIR": "premium_direct", "EarnedPremCeded": "premium_ceded",
    "EarnedPremNet": "premium_net",
    "PostedReserve97": "posted_reserve", "PostedReserves2007": "posted_reserve",
    "GRCODE": "company_code", "GRNAME": "company", "AccidentYear": "accident_year",
    "DevelopmentYear": "development_year", "DevelopmentLag": "lag", "Single": "single",
}


def _data_dir() -> Path:
    """data/cas next to src/ (the book project, a clone of the repository, or JupyterLite)."""
    here = Path(__file__).resolve().parent
    for d in (here.parent / "data" / "cas", Path("data") / "cas", Path("..") / "data" / "cas"):
        if d.is_dir():
            return d
    return here.parent / "data" / "cas"


def load_cas(line: str = "ppauto", edition: str = "1988-1997") -> pd.DataFrame:
    """Read one CAS file: the local copy first, then GitHub, then the CAS web page."""
    name, cas_url, _ = FILES[(line, edition)]
    local = _data_dir() / name
    sources = [local] if local.exists() else []
    sources += [GITHUB_RAW + name, cas_url]
    errors = []
    for src in sources:
        try:
            df = pd.read_csv(src)
            break
        except Exception as e:            # network down, file moved: try the next source
            errors.append(f"{src}: {e}")
    else:
        raise FileNotFoundError("CAS data not found:\n" + "\n".join(errors))
    # strip the line suffix of the first edition (_B private auto, _C commercial auto)
    df.columns = [COLUMNS.get(c.rsplit("_", 1)[0] if c.endswith(("_B", "_C")) else c, c)
                  for c in df.columns]
    return df


def cas_triangle(line: str = "ppauto", edition: str = "1988-1997", measure: str = "paid",
                 company: int | None = None, upper: bool = True) -> pd.DataFrame:
    """Cumulative triangle in the book's format: accident years by ages 12, 24, ..., 120.

    measure: "paid" or "incurred" (incurred includes bulk and IBNR reserves, as in
    Schedule P Part 2). company: a company code, or None for the total of all companies.
    upper=True keeps the cells known at the end of the edition's last calendar year;
    upper=False returns the full square, including the later outcomes.
    """
    df = load_cas(line, edition)
    last_year = FILES[(line, edition)][2]
    if company is not None:
        df = df[df["company_code"] == company]
    if upper:
        df = df[df["development_year"] <= last_year]
    tri = df.pivot_table(index="accident_year", columns="lag", values=measure, aggfunc="sum")
    tri.columns = [12 * int(c) for c in tri.columns]
    tri.index.name, tri.columns.name = None, None
    return tri.astype(float)
