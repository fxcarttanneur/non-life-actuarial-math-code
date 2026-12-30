"""How often does the true reserve fall outside Mack's range?

Simulates many independent motor portfolios with `synthetic_history`, builds the paid
triangle of accident years 2021 to 2025 at 31 December 2025, and compares the chain-ladder
reserve (no tail factor) with the true unpaid amount.

For each portfolio it records:

* the reserve with three sets of factors: volume-weighted, simple average, and regression
  through the origin (which correspond to a variance proportional to C, C^2 and constant);
* the part of the true reserve paid after 60 months, which a triangle of five ages without
  a tail factor cannot project;
* the percentile of the true reserve in a lognormal distribution with Mack's mean and
  standard error.

This check is not part of the book. Run it from the repository folder:

    python checks/chain_ladder_coverage.py            # 500 portfolios, 1 to 2 minutes
    python checks/chain_ladder_coverage.py 100        # fewer portfolios
"""
from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from gitriangle import synthetic_history, triangle  # noqa: E402
from givar import mack  # noqa: E402

FIRST, LAST = 2021, 2025


def seed_for(i: int) -> int:
    """Seed of portfolio i. `synthetic_history` uses seeds s to s+5 for the claims and
    s+1000 to s+1005 for the payments, so nearby seeds would share data; these do not."""
    return 10_000 + 2_000 * (i // 100) + 10 * (i % 100)


def factors(x: np.ndarray, y: np.ndarray) -> dict:
    return {"volume": y.sum() / x.sum(), "simple": (y / x).mean(),
            "regression": (x * y).sum() / (x * x).sum()}


def one_portfolio(seed: int) -> dict:
    _, claims, tx = synthetic_history(FIRST - 1, LAST, seed=seed)
    tri = triangle(claims, tx, "paid", FIRST, LAST)
    c = tri.to_numpy(float)
    n = len(c)
    latest = np.array([c[i, n - 1 - i] for i in range(n)])

    year = pd.to_datetime(claims["accident_date"]).dt.year
    ultimate = claims.groupby(year)["ultimate_amount"].sum().loc[FIRST:LAST].to_numpy()
    out = {"seed": seed, "true": (ultimate - latest).sum()}

    pay = tx[tx["type"] == "payment"]
    ay = pay["claim_id"].map(pd.Series(year.to_numpy(), index=claims["claim_id"]))
    late = ay.between(FIRST, LAST) & (pd.to_datetime(pay["date"]).dt.year > ay + n - 1)
    out["after_60"] = pay.loc[late, "amount"].sum()

    f = pd.DataFrame([factors(c[:n - 1 - j, j], c[:n - 1 - j, j + 1]) for j in range(n - 1)])
    for name in f:
        out[name] = sum(latest[i] * (f[name].iloc[n - 1 - i:].prod() - 1) for i in range(n))

    m = mack(tri)
    out["se"] = m["total_se"]
    s2 = np.log(1 + (m["total_se"] / m["total_reserve"]) ** 2)
    for label, amount in (("percentile", out["true"]),
                          ("percentile_to_60", out["true"] - out["after_60"])):
        out[label] = norm.cdf((np.log(amount / m["total_reserve"]) + s2 / 2) / np.sqrt(s2))
    return out


def report(d: pd.DataFrame) -> None:
    mean, to60 = d["true"].mean(), d["true"] - d["after_60"]
    print(f"{len(d)} portfolios, mean true reserve {mean:,.0f}, "
          f"of which paid after 60 months {d['after_60'].mean() / mean:.1%}")
    print("\nMean error, % of the mean true amount (standard error in brackets)")
    print(f"{'factors':<12}{'full reserve':>18}{'paid to 60 months':>22}")
    for name in ("volume", "simple", "regression"):
        cells = []
        for target in (d["true"], to60):
            e = (d[name] - target) / target.mean()
            cells.append(f"{e.mean():+.1%} ({e.std() / len(d) ** 0.5:.1%})")
        print(f"{name:<12}{cells[0]:>18}{cells[1]:>22}")
    print("\nShare of portfolios with the true amount beyond Mack's lognormal percentile")
    print(f"{'':<12}{'full reserve':>18}{'paid to 60 months':>22}{'expected':>12}")
    a, b = d["percentile"], d["percentile_to_60"]
    for label, fa, fb, exp in (("above 95th", a > .95, b > .95, .05), ("above 90th", a > .9, b > .9, .1),
                               ("below 10th", a < .1, b < .1, .1), ("below 5th", a < .05, b < .05, .05)):
        print(f"{label:<12}{fa.mean():>18.1%}{fb.mean():>22.1%}{exp:>12.0%}")


if __name__ == "__main__":
    n_portfolios = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    workers = max(1, min(8, (os.cpu_count() or 2) // 2))
    with ProcessPoolExecutor(workers) as pool:
        results = pool.map(one_portfolio, map(seed_for, range(n_portfolios)), chunksize=5)
        report(pd.DataFrame(results))
