# Practical Introduction to Non-Life Actuarial Mathematics

### Claims, Reserves, Pricing and Reinsurance with Python

**Companion repository for the book**

**[Run the notebooks in your browser](https://fxcarttanneur.github.io/non-life-actuarial-math-code)**: free, no installation, no account.

[**Get the book on Amazon**](https://www.amazon.com/dp/B0HVFQHHZG)

📄 **[Formula quick reference](QUICK_REFERENCE.md)** ([PDF](QUICK_REFERENCE.pdf)): ten key reserving, loss-model, credibility and reinsurance formulas, each with a Python snippet that checks it.

This repository provides the Python code, Jupyter notebooks and accompanying resources for *Practical Introduction to Non-Life Actuarial Mathematics* by F.-X. Cart-Tanneur.

The purpose of the book and its companion resources is to connect the mathematical foundations of non-life (general, or property and casualty) insurance with practical applications. Each method is introduced intuitively, developed mathematically and illustrated through worked examples that can be reproduced, explored and modified using Python.

The repository is designed to support independent study, university coursework, examination preparation and practical exploration of non-life actuarial mathematics. It follows the SOA general insurance track (GI 101 and GI 301) and overlaps the CAS ratemaking, reserving and loss-model examinations: chain ladder, Bornhuetter–Ferguson, Cape Cod, Mack, Panjer recursion, Bühlmann credibility, GLM ratemaking and excess-of-loss pricing.

---

## What the book covers

The book develops the principal methods used in reserving, pricing and reinsurance for general insurance, in 28 chapters grouped in seven parts.

Topics include:

- **Getting started:** the vocabulary of general insurance and the preparation of policy and claim data.
- **Claims and ultimate losses:** development triangles, the development, expected, Bornhuetter–Ferguson, Benktander, Cape Cod and frequency–severity methods, and the selection of an ultimate estimate.
- **Loss models:** frequency and severity distributions, deductibles and limits, aggregate losses, safety loading and ruin.
- **From losses to premiums:** pure premium, trending, indicated rates, generalized linear models, increased limits, credibility, experience rating and bonus-malus.
- **Practical reserving topics:** changing conditions, unallocated loss adjustment expenses, reserve variability (Mack and bootstrap), discounting and risk margins, premium liabilities and actual-to-expected monitoring.
- **Reinsurance in practice:** proportional and excess-of-loss treaties, pricing an excess-of-loss cover, and reserving for ceded claims.
- **A complete worked case:** pricing and reserving a general insurance portfolio from data to actuarial report.

## Python and Jupyter resources

The accompanying code is an integral part of the learning approach. Every figure in the book is produced by this code, and every figure quoted in the text is checked by the tests in `tests/`.

It allows readers to:

- Reproduce the numerical examples developed in the book.
- Explore reserving and pricing calculations through Python.
- Compare each estimate with the true value, since the examples use a simulated portfolio whose ultimate cost is known.
- Modify parameters and investigate their impact on reserves, premiums and reinsurance costs.
- Develop a practical understanding of the methods used in daily actuarial work.

The resources are intended to complement the explanations in the book, not replace them.

## Who is this resource for?

This book and repository are intended for:

- **University students** studying actuarial science, mathematics, statistics, finance or insurance.
- **Lecturers and academics** looking for practical examples to complement non-life actuarial courses.
- **Actuarial examination candidates** preparing for the general insurance examinations of the SOA and CAS.
- **Junior actuaries and insurance professionals** seeking the methods of reserving and pricing work in one place.
- **Analysts and data scientists** working with insurance data who want the actuarial reasoning behind the numbers.

No prior knowledge of insurance is assumed. Some knowledge of probability and statistics and basic familiarity with Python will be helpful.

## How to use this repository

The repository is intended to be used alongside the book. There are three ways to use the code:

1. **Run in your browser, nothing to install.** Open **https://fxcarttanneur.github.io/non-life-actuarial-math-code**: a JupyterLab session runs in your browser (JupyterLite) and opens the *Start Here* notebook, which links to every chapter (phones get a simpler single-notebook view). The first run takes a few seconds to load Python; your changes stay in your browser only.
2. **Download.** Use *Code > Download ZIP* on this page, or [download the ZIP](https://github.com/fxcarttanneur/non-life-actuarial-math-code/archive/refs/heads/main.zip) directly.
3. **Clone.** `git clone https://github.com/fxcarttanneur/non-life-actuarial-math-code.git`

To run locally (Python 3.11 or later):

```bash
python -m pip install -r requirements.txt
python -m pytest tests          # checks every figure quoted in the book
jupyter lab                     # then open notebooks/
```

Run the examples, then modify the assumptions and parameters to investigate alternative scenarios.

### Code by chapter

| Chapter | Module | Notebook | Online |
|---|---|---|---|
| **Part I: Getting Started** | | | |
| 1. What Is General Insurance Mathematics? | [`gibasics.py`](src/gibasics.py) | [`ch01_general_insurance.ipynb`](notebooks/ch01_general_insurance.ipynb) | [Run in browser](https://fxcarttanneur.github.io/non-life-actuarial-math-code/lab/index.html?path=notebooks/ch01_general_insurance.ipynb) |
| 2. Preparing Insurance Data with Python | [`gidata.py`](src/gidata.py) | [`ch02_preparing_data.ipynb`](notebooks/ch02_preparing_data.ipynb) | [Run in browser](https://fxcarttanneur.github.io/non-life-actuarial-math-code/lab/index.html?path=notebooks/ch02_preparing_data.ipynb) |
| **Part II: Claims and Ultimate Losses** | | | |
| 3. Claim Development Data | [`gitriangle.py`](src/gitriangle.py), [`gicas.py`](src/gicas.py) | [`ch03_claim_development.ipynb`](notebooks/ch03_claim_development.ipynb) | [Run in browser](https://fxcarttanneur.github.io/non-life-actuarial-math-code/lab/index.html?path=notebooks/ch03_claim_development.ipynb) |
| 4. The Development Method | [`gidevelop.py`](src/gidevelop.py) | [`ch04_development_method.ipynb`](notebooks/ch04_development_method.ipynb) | [Run in browser](https://fxcarttanneur.github.io/non-life-actuarial-math-code/lab/index.html?path=notebooks/ch04_development_method.ipynb) |
| 5. The Expected Method | [`giexpected.py`](src/giexpected.py) | [`ch05_expected_method.ipynb`](notebooks/ch05_expected_method.ipynb) | [Run in browser](https://fxcarttanneur.github.io/non-life-actuarial-math-code/lab/index.html?path=notebooks/ch05_expected_method.ipynb) |
| 6. Bornhuetter–Ferguson and Benktander Methods | [`gibf.py`](src/gibf.py) | [`ch06_bf_benktander.ipynb`](notebooks/ch06_bf_benktander.ipynb) | [Run in browser](https://fxcarttanneur.github.io/non-life-actuarial-math-code/lab/index.html?path=notebooks/ch06_bf_benktander.ipynb) |
| 7. Cape Cod and Frequency–Severity Methods | [`gicapecod.py`](src/gicapecod.py) | [`ch07_capecod_freqsev.ipynb`](notebooks/ch07_capecod_freqsev.ipynb) | [Run in browser](https://fxcarttanneur.github.io/non-life-actuarial-math-code/lab/index.html?path=notebooks/ch07_capecod_freqsev.ipynb) |
| 8. Selecting an Ultimate Claim Estimate | [`giselect.py`](src/giselect.py) | [`ch08_selecting_ultimate.ipynb`](notebooks/ch08_selecting_ultimate.ipynb) | [Run in browser](https://fxcarttanneur.github.io/non-life-actuarial-math-code/lab/index.html?path=notebooks/ch08_selecting_ultimate.ipynb) |
| **Part III: Loss Models** | | | |
| 9. Claim Frequency and Severity Distributions | [`gilossmodels.py`](src/gilossmodels.py) | [`ch09_frequency_severity.ipynb`](notebooks/ch09_frequency_severity.ipynb) | [Run in browser](https://fxcarttanneur.github.io/non-life-actuarial-math-code/lab/index.html?path=notebooks/ch09_frequency_severity.ipynb) |
| 10. Coverage Modifications | [`gicoverage.py`](src/gicoverage.py) | [`ch10_coverage_modifications.ipynb`](notebooks/ch10_coverage_modifications.ipynb) | [Run in browser](https://fxcarttanneur.github.io/non-life-actuarial-math-code/lab/index.html?path=notebooks/ch10_coverage_modifications.ipynb) |
| 11. Aggregate Loss Models | [`giaggregate.py`](src/giaggregate.py) | [`ch11_aggregate_loss.ipynb`](notebooks/ch11_aggregate_loss.ipynb) | [Run in browser](https://fxcarttanneur.github.io/non-life-actuarial-math-code/lab/index.html?path=notebooks/ch11_aggregate_loss.ipynb) |
| 12. Safety Loading and Ruin | [`giruin.py`](src/giruin.py) | [`ch12_safety_loading_ruin.ipynb`](notebooks/ch12_safety_loading_ruin.ipynb) | [Run in browser](https://fxcarttanneur.github.io/non-life-actuarial-math-code/lab/index.html?path=notebooks/ch12_safety_loading_ruin.ipynb) |
| **Part IV: From Losses to Premiums** | | | |
| 13. The Pure Premium | [`gipricing.py`](src/gipricing.py) | [`ch13_pure_premium.ipynb`](notebooks/ch13_pure_premium.ipynb) | [Run in browser](https://fxcarttanneur.github.io/non-life-actuarial-math-code/lab/index.html?path=notebooks/ch13_pure_premium.ipynb) |
| 14. Trending Claims and Premiums | [`gipricing.py`](src/gipricing.py) | [`ch14_trending.ipynb`](notebooks/ch14_trending.ipynb) | [Run in browser](https://fxcarttanneur.github.io/non-life-actuarial-math-code/lab/index.html?path=notebooks/ch14_trending.ipynb) |
| 15. From Indicated Loss Cost to Rate | [`gipricing.py`](src/gipricing.py) | [`ch15_indicated_rate.ipynb`](notebooks/ch15_indicated_rate.ipynb) | [Run in browser](https://fxcarttanneur.github.io/non-life-actuarial-math-code/lab/index.html?path=notebooks/ch15_indicated_rate.ipynb) |
| 16. Classification Ratemaking with GLMs | [`giglm.py`](src/giglm.py) | [`ch16_glm.ipynb`](notebooks/ch16_glm.ipynb) | [Run in browser](https://fxcarttanneur.github.io/non-life-actuarial-math-code/lab/index.html?path=notebooks/ch16_glm.ipynb) |
| 17. Increased Limits and Deductible Pricing | [`giilf.py`](src/giilf.py) | [`ch17_ilf_deductibles.ipynb`](notebooks/ch17_ilf_deductibles.ipynb) | [Run in browser](https://fxcarttanneur.github.io/non-life-actuarial-math-code/lab/index.html?path=notebooks/ch17_ilf_deductibles.ipynb) |
| 18. Credibility in Pricing | [`gicred.py`](src/gicred.py) | [`ch18_credibility.ipynb`](notebooks/ch18_credibility.ipynb) | [Run in browser](https://fxcarttanneur.github.io/non-life-actuarial-math-code/lab/index.html?path=notebooks/ch18_credibility.ipynb) |
| 19. Experience Rating, Retrospective Rating and Bonus-Malus | [`giexperience.py`](src/giexperience.py) | [`ch19_experience_rating.ipynb`](notebooks/ch19_experience_rating.ipynb) | [Run in browser](https://fxcarttanneur.github.io/non-life-actuarial-math-code/lab/index.html?path=notebooks/ch19_experience_rating.ipynb) |
| **Part V: Practical Reserving Topics** | | | |
| 20. Adjusting Claims Data for Changing Conditions | [`giadjust.py`](src/giadjust.py) | [`ch20_changing_conditions.ipynb`](notebooks/ch20_changing_conditions.ipynb) | [Run in browser](https://fxcarttanneur.github.io/non-life-actuarial-math-code/lab/index.html?path=notebooks/ch20_changing_conditions.ipynb) |
| 21. Unallocated Loss Adjustment Expenses | [`giulae.py`](src/giulae.py) | [`ch21_ulae.ipynb`](notebooks/ch21_ulae.ipynb) | [Run in browser](https://fxcarttanneur.github.io/non-life-actuarial-math-code/lab/index.html?path=notebooks/ch21_ulae.ipynb) |
| 22. Reserve Variability | [`givar.py`](src/givar.py) | [`ch22_reserve_variability.ipynb`](notebooks/ch22_reserve_variability.ipynb) | [Run in browser](https://fxcarttanneur.github.io/non-life-actuarial-math-code/lab/index.html?path=notebooks/ch22_reserve_variability.ipynb) |
| 23. Discounting and Risk Margins | [`gidiscount.py`](src/gidiscount.py) | [`ch23_discounting_risk_margins.ipynb`](notebooks/ch23_discounting_risk_margins.ipynb) | [Run in browser](https://fxcarttanneur.github.io/non-life-actuarial-math-code/lab/index.html?path=notebooks/ch23_discounting_risk_margins.ipynb) |
| 24. Premium Liabilities and Actual-to-Expected Monitoring | [`gipremliab.py`](src/gipremliab.py) | [`ch24_premium_liabilities.ipynb`](notebooks/ch24_premium_liabilities.ipynb) | [Run in browser](https://fxcarttanneur.github.io/non-life-actuarial-math-code/lab/index.html?path=notebooks/ch24_premium_liabilities.ipynb) |
| **Part VI: Reinsurance in Practice** | | | |
| 25. Reinsurance Basics | [`gireins.py`](src/gireins.py) | [`ch25_reinsurance_basics.ipynb`](notebooks/ch25_reinsurance_basics.ipynb) | [Run in browser](https://fxcarttanneur.github.io/non-life-actuarial-math-code/lab/index.html?path=notebooks/ch25_reinsurance_basics.ipynb) |
| 26. Pricing an Excess-of-Loss Cover | [`gireins.py`](src/gireins.py) | [`ch26_pricing_xl.ipynb`](notebooks/ch26_pricing_xl.ipynb) | [Run in browser](https://fxcarttanneur.github.io/non-life-actuarial-math-code/lab/index.html?path=notebooks/ch26_pricing_xl.ipynb) |
| 27. Reserving for Reinsurance | [`gireins.py`](src/gireins.py) | [`ch27_reserving_reinsurance.ipynb`](notebooks/ch27_reserving_reinsurance.ipynb) | [Run in browser](https://fxcarttanneur.github.io/non-life-actuarial-math-code/lab/index.html?path=notebooks/ch27_reserving_reinsurance.ipynb) |
| **Part VII: A Complete Worked Case** | | | |
| 28. A Complete Worked Case: Pricing and Reserving a General Insurance Portfolio | [`gicase.py`](src/gicase.py) | [`ch28_worked_case.ipynb`](notebooks/ch28_worked_case.ipynb) | [Run in browser](https://fxcarttanneur.github.io/non-life-actuarial-math-code/lab/index.html?path=notebooks/ch28_worked_case.ipynb) |

Each notebook contains the code blocks of its chapter, in an order that runs from top to bottom. Comments after `#` give the values printed in the book.

### Layout

| Folder | Contents |
|---|---|
| `src/` | The Python modules, one or more per chapter |
| `notebooks/` | `00_Start_Here.ipynb`, then one notebook per chapter |
| `tests/` | Tests that reproduce the figures quoted in the book |
| `checks/` | Extra checks that are not in the book: `chain_ladder_coverage.py` compares chain ladder and Mack's range with the true reserve on 500 simulated portfolios |
| `data/cas/` | A copy of the CAS Loss Reserving Database files for the motor lines (Section 3.5) |

The examples use a simulated motor portfolio generated by the code itself (`synthetic_history` in `src/gitriangle.py`). Section 3.5 also loads real triangles from the CAS Loss Reserving Database. The files for private passenger auto and commercial auto are kept in `data/cas/`, so that example still runs if the CAS web page moves; `src/gicas.py` reads them, and `data/cas/README.md` gives the source, the acknowledgement asked for by the CAS and a checksum for each file.

### Notes

- The cross-checks against the `chainladder` package (Chapters 3 and 4) are skipped in the browser, where that package is not available; install it locally to run them.
- Simulations use fixed seeds; results match the book exactly with the versions in `requirements.txt` and within sampling error otherwise.

## The series

**Practical Introduction to Actuarial Mathematics with Python** is a series of hands-on guides to the mathematics behind insurance, written for students, exam candidates and early-career actuaries. Each book develops the methods step by step, with worked examples and Python code that reproduces every figure. Free notebooks run in your web browser, with nothing to install. *Life Actuarial Mathematics* covers interest, mortality, annuities, premiums and reserves. Its companion, *Non-Life Actuarial Mathematics*, covers claims, reserving, pricing and reinsurance.

## About the author

**F.-X. Cart-Tanneur** holds an MSc in Finance from Paris II University and is an alumnus of IMD Business School.

With more than two decades of experience in the insurance industry, particularly in capital, risk management and finance, he brings practical industry experience to the methods used in reserving, pricing and reinsurance.

His objective in writing this book is to provide students and young professionals with a solid mathematical foundation, combining theoretical rigour with practical applications.

---

## Book and resources

📖 **Book:** [Practical Introduction to Non-Life Actuarial Mathematics – Amazon](https://www.amazon.com/dp/B0HVFQHHZG)

💻 **Code and notebooks:** [Non-Life Actuarial Mathematics – GitHub](https://github.com/fxcarttanneur/non-life-actuarial-math-code)

▶️ **Run in your browser:** [https://fxcarttanneur.github.io/non-life-actuarial-math-code](https://fxcarttanneur.github.io/non-life-actuarial-math-code)

📘 **Companion book:** [Practical Introduction to Life Actuarial Mathematics – Amazon](https://www.amazon.com/dp/B0HRKQ1HJD)

## License

The code is released under the MIT License (see `LICENSE`). The text of the book is copyright F.-X. Cart-Tanneur, all rights reserved.

---

*The book and its accompanying computational resources aim to make non-life actuarial mathematics more accessible, practical and reproducible for students, academics and professionals.*
