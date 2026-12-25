"""Parse pathology tumor location strings (RA, RAL, LPL, RTZ, 'posterior midline', apex/base) into structured fields.

Vocabulary (verified on all 163 tumors of tumors.csv): the codes are positions on an axial clock ring around the
gland, not a base-to-apex sextant grid. Twelve positions, 30 degrees apart, starting at anterior midline (0) and
going toward each side: A (anterior, 30), AL (anterior lateral, 60), L (lateral, 90), PL (posterior lateral, 120),
P (posterior, 150), then posterior midline (180). With a side prefix R/L: RA, RAL, RL (right lateral, mid-lateral
ring position, not 'right side'), RPL, RP, LA, LAL, LL, LPL, LP. Angles are signed: right negative, left positive.
Zone codes PZ/TZ/CZ may stand alone or follow a side (RTZ). A multi-code string lists the ring positions the tumor
spans. The tumor sheet has no apex/base level, so level is only parsed from words.
Unknown tokens are kept in `unparsed`, never dropped.

Irregular spellings (decision for each):
    PM / AM                      posterior / anterior midline.
    Midline anterior             same as 'anterior midline'.
    Anterior & Posterior midline two midlines (angles 0 and 180); the '&' is a list separator.
    R & L anterior               RA and LA (angles -30 and 30); no AL is added.
    Right midline                midline with unspecified A/P (angles 0 and 180); the side word is not used
                                 because a midline position has no side. Not guessed to be A or P.
    RAZ                          unknown trailing letter. Kept in `unparsed`; only the certain part is used: side R,
                                 anterior half (angles -30, -60). Flagged via `unparsed`.
    lAL and other case variants  case-insensitive.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

SECTORS = ("A", "AL", "L", "PL", "P")
ZONES = ("PZ", "TZ", "CZ")
SECTOR_AP = {"A": "A", "AL": "A", "PL": "P", "P": "P"}
SECTOR_ANGLE = {"A": 30, "AL": 60, "L": 90, "PL": 120, "P": 150}
MIDLINE_ANGLE = {"A": (0,), "P": (180,), "M": (0, 180)}
_SPLIT = re.compile(r"[,;/|&]+|\band\b|\s{2,}", re.IGNORECASE)
_CODE = re.compile(r"^([RL])?(AL|PL|A|P|L|TZ|PZ|CZ)?$")
_PARTIAL = re.compile(r"^([RL])(A|P)[A-Z]$")
_PRE = ((re.compile(r"\banterior\s*&\s*posterior\s+midline\b", re.IGNORECASE), "anterior midline, posterior midline"),
        (re.compile(r"\bR\s*&\s*L\s+anterior\b", re.IGNORECASE), "RA, LA"),
        (re.compile(r"\bR\s*&\s*L\s+posterior\b", re.IGNORECASE), "RP, LP"))
_WORDS = {"apex": ("level", "apex"), "apical": ("level", "apex"), "base": ("level", "base"),
          "basal": ("level", "base"), "mid": ("level", "mid"), "midgland": ("level", "mid"),
          "mid-gland": ("level", "mid"), "right": ("side", "R"), "left": ("side", "L"),
          "bilateral": ("side", "RL"), "anterior": ("ap", "A"), "posterior": ("ap", "P")}
_MIDLINE_TAGS = {"anterior": "A", "a": "A", "posterior": "P", "p": "P", "right": "M", "left": "M"}


@dataclass(frozen=True)
class ParsedLocation:
    """Structured tumor location. Empty sets mean 'not stated', not 'excluded'."""
    sides: frozenset = frozenset()
    ap: frozenset = frozenset()
    zones: frozenset = frozenset()
    sectors: frozenset = frozenset()
    levels: frozenset = frozenset()
    midline: frozenset = frozenset()
    unparsed: tuple = field(default_factory=tuple)
    angles: frozenset = frozenset()

    @property
    def empty(self) -> bool:
        return not (self.sides or self.ap or self.zones or self.sectors or self.levels or self.midline)

    def as_dict(self) -> dict:
        d = {k: ";".join(sorted(getattr(self, k))) for k in
             ("sides", "ap", "zones", "sectors", "levels", "midline")}
        return d | {"unparsed": ";".join(self.unparsed), "angles": ";".join(str(a) for a in sorted(self.angles))}


def _prepare(text: str) -> str:
    out = str(text).strip()
    for pat, rep in _PRE:
        out = pat.sub(rep, out)
    return out


def parse_location(text) -> ParsedLocation:
    """Parse one location string; NaN/None/blank give an empty ParsedLocation."""
    if text is None or (isinstance(text, float) and text != text) or not str(text).strip():
        return ParsedLocation()
    sides, ap, zones, sectors, levels, midline, angles, bad = set(), set(), set(), set(), set(), set(), set(), []
    for raw in _SPLIT.split(_prepare(text)):
        tok = " ".join(raw.lower().replace("-", " ").split()) if raw else ""
        if not tok:
            continue
        words = tok.split()
        if tok in ("pm", "am"):
            tag = "P" if tok == "pm" else "A"
            midline.add(tag)
            ap.add(tag)
            angles.update(MIDLINE_ANGLE[tag])
            continue
        if "midline" in words:
            rest = [w for w in words if w != "midline"]
            tag = _MIDLINE_TAGS.get(rest[0]) if rest else "M"
            if tag is None:
                bad.append(raw.strip())
                continue
            midline.add(tag)
            angles.update(MIDLINE_ANGLE[tag])
            if tag != "M":
                ap.add(tag)
            continue
        if all(w in _WORDS for w in words) or tok in _WORDS:
            for w in ([tok] if tok in _WORDS else words):
                kind, val = _WORDS[w]
                {"level": levels, "side": sides, "ap": ap}[kind].update(val if kind == "side" else [val])
            continue
        compact = tok.upper().replace(" ", "")
        m = _CODE.match(compact)
        if not m:
            p = _PARTIAL.match(compact)
            if p:
                side, half = p.groups()
                sides.add(side)
                ap.add(half)
                secs = ("A", "AL") if half == "A" else ("P", "PL")
                sectors.update(f"{side}{s}" for s in secs)
                sign = -1 if side == "R" else 1
                angles.update(sign * SECTOR_ANGLE[s] for s in secs)
            bad.append(raw.strip())
            continue
        side, sec = m.group(1), m.group(2)
        if side and sec is None:
            sides.add(side)
        elif sec in ZONES:
            zones.add(sec)
            if side:
                sides.add(side)
        elif sec:
            if side is None:
                if sec == "L":
                    sides.add("L")
                elif sec in ("A", "P"):
                    ap.add(sec)
                else:
                    bad.append(raw.strip())
                continue
            sides.add(side)
            sectors.add(f"{side}{sec}")
            angles.add((-1 if side == "R" else 1) * SECTOR_ANGLE[sec])
            if sec in SECTOR_AP:
                ap.add(SECTOR_AP[sec])
        else:
            bad.append(raw.strip())
    return ParsedLocation(frozenset(sides), frozenset(ap), frozenset(zones), frozenset(sectors),
                          frozenset(levels), frozenset(midline), tuple(bad), frozenset(angles))
