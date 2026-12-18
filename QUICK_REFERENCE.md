# Quick reference: non-life actuarial formulas in Python

Key formulas from *Practical Introduction to Non-Life Actuarial Mathematics*, each with a short snippet that checks it with this repo's `src` modules. Run the snippets from the repo root, or paste them into the [browser notebooks](https://fxcarttanneur.github.io/non-life-actuarial-math-code/). The outputs shown were produced by running each snippet. The development and Mack examples use the real CAS Loss Reserving Database triangles stored in `data/cas`.

Full derivations and worked examples: **[Practical Introduction to Non-Life Actuarial Mathematics on Amazon](https://www.amazon.com/dp/B0HVFQHHZG)**. The exam labels are a guide; Appendix E of the book maps every chapter to the SOA GI track and CAS examinations.

| Formula | Chapter | Exam topic |
|---|---|---|
| [Age-to-age factors, volume-weighted](#1-age-to-age-factors-volume-weighted) | 4 | GI 101; CAS basic reserving |
| [Cumulative development factors and ultimate](#2-cumulative-development-factors-and-ultimate) | 4 | GI 101; CAS basic reserving |
| [Mack standard error of the reserve](#3-mack-standard-error-of-the-reserve) | 22 | GI 301; CAS reserve variability |
| [Bornhuetter-Ferguson](#4-bornhuetter-ferguson) | 6 | GI 101; CAS basic reserving |
| [Limited expected value, Pareto](#5-limited-expected-value-pareto) | 10 | SOA short-term loss models; CAS MAS-I |
| [Loss elimination ratio](#6-loss-elimination-ratio) | 10 | SOA short-term loss models; GI 301 |
| [Panjer recursion, compound Poisson](#7-panjer-recursion-compound-poisson) | 11 | SOA short-term loss models; CAS MAS-I |
| [Ruin probability, exponential claims](#8-ruin-probability-exponential-claims) | 12 | SOA short-term loss models |
| [Buhlmann credibility](#9-buhlmann-credibility) | 18 | GI 101; CAS MAS-II |
| [Excess-of-loss layer](#10-excess-of-loss-layer) | 25 | GI 301; CAS advanced ratemaking |

## 1. Age-to-age factors, volume-weighted

Chapter 4 · GI 101; CAS basic reserving

$\hat f_j=\dfrac{\sum_i C_{i,j+1}}{\sum_i C_{i,j}}$

```python
import sys; sys.path.insert(0, 'src')
from gicas import cas_triangle
from gidevelop import average_factors
tri = cas_triangle('ppauto', '1988-1997', 'paid')   # real CAS industry data
print(average_factors(tri, 'volume').round(3).tolist())
```

Output:

```
[1.807, 1.2, 1.089, 1.043, 1.02, 1.01, 1.005, 1.003, 1.001]
```

## 2. Cumulative development factors and ultimate

Chapter 4 · GI 101; CAS basic reserving

$F_j=\prod_{k\ge j}\hat f_k,\qquad \hat U_i=C_{i,\text{latest}}\,F_{j(i)}$

```python
import sys; sys.path.insert(0, 'src')
from gicas import cas_triangle
from gidevelop import average_factors, cumulative_factors
tri = cas_triangle('ppauto', '1988-1997', 'paid')
cdf = cumulative_factors(average_factors(tri, 'volume'))
print(cdf.round(3).tolist())
```

Output:

```
[2.559, 1.417, 1.181, 1.084, 1.04, 1.019, 1.009, 1.004, 1.001, 1.0]
```

## 3. Mack standard error of the reserve

Chapter 22 · GI 301; CAS reserve variability

$\widehat{\mathrm{mse}}(\hat R_i)=\hat C_{i,J}^2\sum_j\dfrac{\hat\sigma_j^2}{\hat f_j^2}\Big(\dfrac{1}{\hat C_{i,j}}+\dfrac{1}{\sum_k C_{k,j}}\Big)$

```python
import sys; sys.path.insert(0, 'src')
from gicas import cas_triangle
from givar import mack
m = mack(cas_triangle('ppauto', '1988-1997', 'paid'))
print(round(m['total_reserve']), round(m['total_se']))
```

Output:

```
17138459 699447
```

## 4. Bornhuetter-Ferguson

Chapter 6 · GI 101; CAS basic reserving

$\hat U^{BF}=C+\Big(1-\dfrac{1}{F}\Big)\,\mathrm{ELR}\cdot P$

```python
import sys; sys.path.insert(0, 'src')
import pandas as pd
from gibf import bornhuetter_ferguson
latest = pd.Series([900.0, 600.0]); cdf = pd.Series([1.10, 2.00]); expected = pd.Series([1000.0, 1100.0])
print(bornhuetter_ferguson(latest, cdf, expected).round(1).to_dict('list'))
```

Output:

```
{'latest': [900.0, 600.0], 'cdf': [1.1, 2.0], 'expected_ultimate': [1000.0, 1100.0], 'pct_unreported': [0.1, 0.5], 'bf_ibnr': [90.9, 550.0], 'bf_ultimate': [990.9, 1150.0]}
```

## 5. Limited expected value, Pareto

Chapter 10 · SOA short-term loss models; CAS MAS-I

$E[X\wedge u]=\dfrac{\theta}{\alpha-1}\Big[1-\Big(\dfrac{\theta}{\theta+u}\Big)^{\alpha-1}\Big]$

```python
import sys; sys.path.insert(0, 'src')
from gicoverage import lev
print(round(lev('pareto', {'alpha': 3, 'theta': 2000}, 1000), 4))
```

Output:

```
555.5556
```

## 6. Loss elimination ratio

Chapter 10 · SOA short-term loss models; GI 301

$\mathrm{LER}(d)=E[X\wedge d]/E[X]$

```python
import sys; sys.path.insert(0, 'src')
from gicoverage import ler
print(round(ler('pareto', {'alpha': 3, 'theta': 2000}, 500), 4))
```

Output:

```
0.36
```

## 7. Panjer recursion, compound Poisson

Chapter 11 · SOA short-term loss models; CAS MAS-I

$g_s=\dfrac{1}{1-af_0}\sum_{j=1}^{s}\Big(a+\dfrac{bj}{s}\Big)f_j\,g_{s-j}$

```python
import sys; sys.path.insert(0, 'src')
import numpy as np
from giaggregate import panjer
g = panjer('poisson', np.array([0.0, 0.5, 0.3, 0.2]), n=5, lam=2.0)
print(np.round(g, 5).tolist())
```

Output:

```
[0.13534, 0.13534, 0.14887, 0.15789, 0.12473]
```

## 8. Ruin probability, exponential claims

Chapter 12 · SOA short-term loss models

$\psi(u)=\dfrac{1}{1+\theta}\,e^{-Ru},\qquad R=\dfrac{\theta\beta}{1+\theta}$

```python
import sys; sys.path.insert(0, 'src')
from giruin import exponential_ruin
print(round(exponential_ruin(u=10.0, beta=1.0, theta=0.2), 5))
```

Output:

```
0.1574
```

## 9. Buhlmann credibility

Chapter 18 · GI 101; CAS MAS-II

$Z=\dfrac{n}{n+k},\quad k=\dfrac{\mathrm{EPV}}{\mathrm{VHM}},\quad \hat\mu_i=\bar X+Z(\bar X_i-\bar X)$

```python
import sys; sys.path.insert(0, 'src')
import pandas as pd
from gicred import buhlmann
x = pd.DataFrame([[3, 5, 4], [8, 6, 7], [2, 3, 1]])
b = buhlmann(x)
print(round(b['k'], 4), round(b['z'], 4), b['premium'].round(3).tolist())
```

Output:

```
0.1667 0.9474 [4.018, 6.86, 2.123]
```

## 10. Excess-of-loss layer

Chapter 25 · GI 301; CAS advanced ratemaking

$Y=\min\{\max(X-a,0),\,\ell\}$

```python
import sys; sys.path.insert(0, 'src')
from gireins import layer
print(layer([50_000, 120_000, 400_000], attach=100_000, limit=200_000).tolist())
```

Output:

```
[0.0, 20000.0, 200000.0]
```

---

Companion book: [Practical Introduction to Life Actuarial Mathematics](https://www.amazon.com/dp/B0HRKQ1HJD), code at [life-actuarial-math-code](https://github.com/fxcarttanneur/life-actuarial-math-code).
