"""Tests for the pathology location-code parser, using the gold-file strings."""
import pytest

from pcgrade.labels.location_codes import parse_location

GOLD_104 = "posterior midline, RP, RPL, RL, RAL, RA, anterior midline, LA, LAL, LL, LPL, LP"


def test_simple_sector():
    p = parse_location("RA")
    assert p.sides == {"R"} and p.ap == {"A"} and p.sectors == {"RA"} and not p.zones


def test_zone_with_side():
    p = parse_location("RA, RAL, RTZ")
    assert p.sides == {"R"} and p.zones == {"TZ"} and p.sectors == {"RA", "RAL"} and p.ap == {"A"}


def test_lateral_is_not_side_only():
    p = parse_location("RL")
    assert p.sectors == {"RL"} and p.sides == {"R"} and not p.ap


def test_bare_zone_and_midline():
    p = parse_location("LAL, LL, LPL, LP, posterior midline, RP, TZ")
    assert p.sides == {"L", "R"} and p.zones == {"TZ"} and p.midline == {"P"} and p.ap == {"A", "P"}


def test_whole_gland_string():
    p = parse_location(GOLD_104)
    assert p.sides == {"L", "R"} and p.midline == {"A", "P"} and len(p.sectors) == 10 and not p.unparsed


def test_levels_and_words():
    p = parse_location("apex; right posterior")
    assert p.levels == {"apex"} and p.sides == {"R"} and p.ap == {"P"}
    assert parse_location("Base, LPL").levels == {"base"}


@pytest.mark.parametrize("v", [None, float("nan"), "", "  "])
def test_blank(v):
    assert parse_location(v).empty


def test_unparsed_kept():
    assert parse_location("RA, xyz").unparsed == ("xyz",)


def test_ring_angles():
    p = parse_location("RA, RAL, RL, LPL, posterior midline, anterior midline")
    assert p.angles == {-30, -60, -90, 120, 180, 0}


@pytest.mark.parametrize("text,angles", [
    ("PM, LP", {180, 150}), ("Midline anterior, RA", {0, -30}),
    ("Anterior & Posterior midline, LP", {0, 180, 150}), ("Anterior midline, R & L anterior", {0, -30, 30}),
    ("Right midline, RP", {0, 180, -150}), ("lAL", {60})])
def test_irregular_codes(text, angles):
    p = parse_location(text)
    assert p.angles == angles and not p.unparsed


def test_raz_partial_is_flagged():
    p = parse_location("RAZ")
    assert p.unparsed == ("RAZ",) and p.sides == {"R"} and p.ap == {"A"} and p.angles == {-30, -60}


def test_no_code_in_real_vocabulary_is_unparsed_empty():
    assert parse_location("xyz").empty
