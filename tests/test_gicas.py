"""Tests for src/gicas.py: the CAS motor files kept in data/cas/ and the figures of Section 3.5."""

import hashlib
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gicas import FILES, cas_triangle, load_cas  # noqa: E402

# SHA-256 of the files as downloaded from the CAS web page on 10 December 2026
SHA256 = {
    "ppauto_pos.csv": "d8d06ffbeaba7e6ce896a70417ef58fbc9840b71caffcbe488fb58fa59536ec9",
    "comauto_pos.csv": "568a16c666d82e1871658e31ba0280257b846a313c050c6f7eaaaf2d3c009e0b",
    "ppauto_pos_98-07.csv": "6e838f1e44c67218133ef1c8e28ca2b34b9f21ba4ee94de408c412638f798d96",
    "comauto_pos_98-07.csv": "5012bd4c9048e300669e2f4fc915850449099e159481b4c3349b574f6f00afe1",
}


@pytest.mark.parametrize("name", sorted(SHA256))
def test_local_copy_is_unchanged(name):
    data = (ROOT / "data" / "cas" / name).read_bytes()
    assert hashlib.sha256(data).hexdigest() == SHA256[name]


@pytest.mark.parametrize("key", sorted(FILES))
def test_each_file_reads_with_common_columns(key):
    df = load_cas(*key)
    assert {"company_code", "accident_year", "lag", "paid", "incurred", "premium_net"} <= set(df.columns)
    first = int(key[1][:4])
    assert sorted(df["accident_year"].unique()) == list(range(first, first + 10))
    assert sorted(df["lag"].unique()) == list(range(1, 11))


def test_private_auto_industry_triangle_section_3_5():
    pp = cas_triangle("ppauto", "1988-1997", "paid")
    assert list(pp.index) == list(range(1988, 1998))
    assert list(pp.columns) == list(range(12, 121, 12))
    assert pp.loc[1988, 12] == 3092818
    assert pp.loc[1988, 24] == 5942711
    assert pp.loc[1989, 36] == 8219551
    assert pp.loc[1990, 12] == 4015052
    assert pp.loc[1997, 24] != pp.loc[1997, 24]      # NaN: after the valuation date


def test_private_auto_factors_section_3_5():
    pp = cas_triangle("ppauto", "1988-1997", "paid")
    cols = list(pp.columns)
    f = [pp[b].sum() / pp.loc[pp[b].notna(), a].sum() for a, b in zip(cols[:-1], cols[1:])]
    assert round(f[0], 3) == 1.807
    assert round(f[-1], 3) == 1.001


def test_full_square_holds_the_later_outcomes():
    full = cas_triangle("ppauto", "1988-1997", "paid", upper=False)
    assert full.notna().all().all()
    assert full.loc[1988, 12] == 3092818
