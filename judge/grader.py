"""Grader for Company Enrichment: hq, industry, employee_band, founded_year, linkedin_url. Industry goes to a model judge."""
from __future__ import annotations

import json
import math
import re
import time
import unicodedata
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

import yaml

HERE = Path(__file__).resolve().parent
CONFIG = yaml.safe_load((HERE / "config.yaml").read_text())
FIELDS = CONFIG["judge"]["fields"]
PLACES = json.loads((HERE / "places.json").read_text())
METROS = json.loads((HERE / "metros.json").read_text())


def _norm_text(raw: str | None) -> str:
    text = unicodedata.normalize("NFKD", str(raw or ""))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", text.strip().lower())


def _compact(text: str) -> str:
    """Letters and digits only, so "Mc Kinney" and "McKinney" read alike."""
    return re.sub(r"[^a-z0-9]", "", text)


ABBREVIATIONS = {"st": "saint", "ste": "sainte", "mt": "mount", "ft": "fort"}


def _place_key(name: str) -> str:
    """A US place name as metros.json keys it: its words, with "St." read as Saint, so "St. Louis" and "Saint-Louis"
    are one name ("West Chester" and "Westchester" stay two)."""
    return " ".join(ABBREVIATIONS.get(w, w) for w in re.findall(r"[a-z0-9]+", _norm_text(name)))


def _build_country_map() -> dict[str, str]:
    out: dict[str, str] = {}
    for row in PLACES.get("countries") or []:
        iso2 = str(row["iso2"]).upper()
        for alias in [iso2, row.get("iso3", ""), *(row.get("names") or [])]:
            if alias:
                out[_norm_text(alias)] = iso2
    for uk in ("uk", "england", "great britain", "united kingdom"):
        out[uk] = "GB"
    for us in ("us", "usa", "u.s.", "u.s.a.", "united states", "united states of america"):
        out[us] = "US"
    return out


def _build_city_map() -> dict[str, str]:
    """City name or alias -> canonical city. A locality listed with `in` reads as its parent city."""
    rows = PLACES.get("cities") or []
    canonical = {row["name"]: row.get("in") or row["name"] for row in rows}
    out: dict[str, str] = {}
    for row in rows:
        target = _norm_text(canonical.get(row["name"], row["name"]))
        for name in [row["name"], *(row.get("aliases") or [])]:
            out[_norm_text(name)] = target
    return out


COUNTRY_MAP = _build_country_map()
CITY_MAP = _build_city_map()
COMPACT_CITY_MAP: dict[str, str] = {}
for _name, _city in CITY_MAP.items():
    COMPACT_CITY_MAP.setdefault(_compact(_name), _city)
HQ_RULES = FIELDS["hq"]["metro"]["rules"]


def _build_us_places() -> dict[str, tuple[str, dict[str, set[str]]]]:
    """Place key -> (state of the name's most populous place, metros of the name's place in each state). The rules'
    "City, ST" readings cover places the Census lists under another name or not at all (a borough is a county, not a
    place) and become the name's principal reading."""
    out: dict[str, tuple[str, dict[str, set[str]]]] = {}
    for row in METROS.get("cities") or []:
        state = row["place"].rsplit(", ", 1)[1]
        by_state: dict[str, set[str]] = {}
        for other, metro in row.get("also") or []:
            by_state.setdefault(other, set()).add(metro)
        by_state[state] = set(row.get("metros") or [])
        out[_place_key(row["name"])] = (state, by_state)
    for name, code in (HQ_RULES.get("city_metros") or {}).items():
        city, state = name.rsplit(", ", 1)
        _, by_state = out.get(_place_key(city), (state, {}))
        out[_place_key(city)] = (state, {**by_state, state: {code}})
    return out


US_PLACES = _build_us_places()
CBSA = {code: row["cbsa"] for code, row in METROS["metros"].items()}
NO_PLACE = {_norm_text(name) for name in HQ_RULES.get("key_no_place") or []}
SAME_AREA = [tuple(pair) for pair in HQ_RULES.get("same_area") or []]
DIFFERENT_AREA = [tuple(pair) for pair in HQ_RULES.get("different_area") or []]
PLACE_SPLIT = re.compile(r"\s+or\s+|\s+[-–]\s+|[,/()]")
CITY_NAMES = set(CITY_MAP.values())
# Countries that are one city: any city named inside them is the city.
CITY_STATES = {"SG", "HK", "MO", "MC", "VA"}
# US state/territory names and postal codes, which vendors write between the city and the country ("D.C." is DC).
US_STATE_NAMES = (
    "Alabama", "Alaska", "Arizona", "Arkansas", "California", "Colorado", "Connecticut", "Delaware",
    "District of Columbia", "Florida", "Georgia", "Hawaii", "Idaho", "Illinois", "Indiana", "Iowa", "Kansas",
    "Kentucky", "Louisiana", "Maine", "Maryland", "Massachusetts", "Michigan", "Minnesota", "Mississippi", "Missouri",
    "Montana", "Nebraska", "Nevada", "New Hampshire", "New Jersey", "New Mexico", "New York", "North Carolina",
    "North Dakota", "Ohio", "Oklahoma", "Oregon", "Pennsylvania", "Puerto Rico", "Rhode Island", "South Carolina",
    "South Dakota", "Tennessee", "Texas", "Utah", "Vermont", "Virginia", "Washington", "West Virginia", "Wisconsin",
    "Wyoming",
)
US_STATE_CODES = (
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "DC", "FL", "GA", "HI", "ID", "IL", "IN", "IA", "KS", "KY", "LA",
    "ME", "MD", "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH", "NJ", "NM", "NY", "NC", "ND", "OH", "OK", "OR",
    "PA", "PR", "RI", "SC", "SD", "TN", "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY",
)
US_STATES = {_norm_text(name): code for name, code in zip(US_STATE_NAMES, US_STATE_CODES)}
US_STATES.update({code.lower(): code for code in US_STATE_CODES})
US_STATES["d.c."] = "DC"


def _city(piece: str) -> str:
    norm = _norm_text(piece)
    return CITY_MAP.get(norm) or COMPACT_CITY_MAP.get(_compact(norm)) or norm


def _us_metros(names: list[str], state: str | None) -> tuple[set[str], set[str]]:
    """Metros of the US places named, as written: the reading (the named state's most populous place of the name, else
    the name's most populous place) and every place the name could be. The Census name is looked up first, so a
    GeoNames alias of another city ("Bryn Mawr" for Bryn Mawr-Skyway, WA) does not replace it."""
    reading, every = set(), set()
    for name in names:
        place = US_PLACES.get(_place_key(name)) or US_PLACES.get(_place_key(_city(name)))
        if place is None:
            continue
        principal, by_state = place
        if state:
            reading |= by_state.get(state, set())
            every |= by_state.get(state, set())
        else:
            reading |= by_state[principal]
            every |= set().union(*by_state.values())
    return reading, every


def _one_name(a: str, b: str) -> bool:
    """One place written two ways: "Frankfurt am Main" and "Frankfurt", "Alresford" and "New Alresford": the shorter
    name's words all appear in the longer one, unless both are cities the table knows apart ("York", "New York")."""
    if a in CITY_NAMES and b in CITY_NAMES:
        return False
    wa, wb = set(re.findall(r"[a-z0-9]+", a)), set(re.findall(r"[a-z0-9]+", b))
    return bool(wa and wb) and (wa <= wb or wb <= wa)


def _pair_in(pairs: list[tuple[str, str]], a: set[str], b: set[str]) -> bool:
    """True when one metro of a pair is in `a` and the other is in `b`."""
    return any((x in a and y in b) or (y in a and x in b) for x, y in pairs)


def _same_metro(a: set[str], b: set[str]) -> bool:
    """One Census metropolitan area (the CBSA, so Tampa and St. Petersburg match), less the rules' different areas,
    plus their same areas."""
    return any(
        not _pair_in(DIFFERENT_AREA, {x}, {y}) and (CBSA[x] == CBSA[y] or _pair_in(SAME_AREA, {x}, {y}))
        for x in a
        for y in b
    )


def _parse_hq(raw: str | None) -> tuple[list[str], set[str], list[str], str | None]:
    """City readings, country codes, the cities as written, and the US state when exactly one is named.
    "Sandton, Johannesburg, ZA" and "Palo Alto or San Francisco, US" give every city they name; "RO or Romania" and
    "England/GB" every country; "Arlington, VA, US" the state VA."""
    parts = [p.strip() for p in str(raw or "").split(",") if p.strip()]
    if not parts:
        return [], set(), [], None
    countries = {COUNTRY_MAP.get(_norm_text(c), _norm_text(c)) for c in re.split(r"\s+or\s+|/", parts[-1]) if c.strip()}
    cities, names, states = [], [], set()
    saw_washington_part = False
    for i, part in enumerate(parts[:-1]):
        for piece in PLACE_SPLIT.split(part):
            norm = _norm_text(piece)
            if not norm:
                continue
            # After the first part, a state is the state and other names count only when they are known cities:
            # "Buffalo, New York" names the state, not New York City.
            if i and (state := US_STATES.get(norm)):
                if norm == "washington":
                    saw_washington_part = True
                states.add(state)
            elif i == 0 or _city(piece) in CITY_NAMES:
                cities.append(_city(piece))
                names.append(norm)
    if saw_washington_part and "DC" in states:
        states.discard("WA")
        cities.append(_city("washington"))
        names.append("washington")
    return cities, countries, names, states.pop() if len(states) == 1 else None


def grade_hq(truth: str | None, pred: str | None) -> str:
    if not truth:
        return "not_scoreable"
    if not pred:
        return "wrong"
    t_cities, t_countries, t_names, t_state = _parse_hq(truth)
    if t_cities and set(t_cities) <= NO_PLACE:
        return "not_scoreable"
    p_cities, p_countries, p_names, p_state = _parse_hq(pred)
    if not t_countries & p_countries:
        return "wrong"
    if not t_cities or t_countries <= CITY_STATES:
        return "correct"
    # One city name in two US states is two places ("Portland, OR" and "Portland, ME"): their metros decide.
    states_apart = "US" in t_countries and None not in (t_state, p_state) and t_state != p_state
    if not states_apart and (set(t_cities) & set(p_cities) or any(_one_name(t, p) for t in t_cities for p in p_cities)):
        return "correct"
    if "US" not in t_countries:
        return _model_grade("hq", truth, pred)
    # Right when the readings share a metro, wrong when no places the names could be do. Otherwise a name without a
    # state is ambiguous ("Arlington" reads as Arlington, TX, but Arlington, VA lies in Washington's metro) and the
    # model judge decides.
    t_reading, t_every = _us_metros(t_names, t_state)
    p_reading, p_every = _us_metros(p_names, p_state)
    if t_reading and p_reading:
        if _same_metro(t_reading, p_reading):
            return "correct"
        if not _same_metro(t_every, p_every):
            return "wrong"
    return _model_grade("hq", truth, pred)


def _industry_norm(text: str) -> str:
    text = "".join(ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9]+", " ", text.lower().replace("&", " and ")).strip()


class Verdict(str):
    """A verdict: "correct", "wrong" or "not_scoreable". `rationale` is the model judge's reason when the model decided."""

    rationale: str | None = None


VERDICT = {
    "type": "object",
    "properties": {"match": {"type": "boolean"}, "rationale": {"type": "string"}},
    "required": ["match", "rationale"],
    "additionalProperties": False,
}


def _model_grade(field: str, reference: Any, provider: Any) -> Verdict:
    """The verdict of the field's model judge in config.yaml, for cases the code above cannot settle. A failed call is
    tried twice more before the error is raised."""
    from harness import llm

    judge = FIELDS[field]["model"]
    for attempt in range(3):
        try:
            answer, _ = llm.extract(
                system_prompt=judge["question"],
                user_content=json.dumps({"reference": reference, "provider": provider}, ensure_ascii=False),
                schema=VERDICT,
                schema_name=f"{field}_verdict",
                model=judge["name"],
                reasoning_effort=judge["effort"],
            )
            break
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2 ** (attempt + 1))
    verdict = Verdict("correct" if answer["match"] else "wrong")
    verdict.rationale = answer["rationale"]
    return verdict


def grade_industry(truth: str | None, pred: str | None) -> str:
    """Right when the answer's primary industry is the key's own words; otherwise the model judge decides."""
    if not truth:
        return "not_scoreable"
    if not pred or not str(pred).strip():
        return "wrong"
    if _industry_norm(str(pred)) == _industry_norm(str(truth)):
        return "correct"
    return _model_grade("industry", str(truth), [str(pred)])


def _parse_band(raw: Any) -> tuple[int, int | None] | None:
    """(min, max) of "51-200", (n, n) of "52", (10001, None) of "10001+"."""
    if raw is None:
        return None
    s = str(raw).replace(",", "").strip()
    if s.lower() == "myself only":  # LinkedIn's size label for a one-person company
        return (1, 1)
    if m := re.match(r"^(\d+)\s*[-–]\s*(\d+)$", s):
        return (int(m.group(1)), int(m.group(2)))
    if m := re.match(r"^(\d+)\+$", s):
        return (int(m.group(1)), None)
    if m := re.match(r"^(\d+)$", s):
        return (int(m.group(1)), int(m.group(1)))
    return None


def _lower_two(band: tuple[int, int | None]) -> tuple[int, int | None]:
    return (2 if band[0] == 1 else band[0], band[1])


def _in_band(value: int, band: tuple[int, int | None], open_band: bool) -> bool:
    low, high = band
    if high is None and not open_band:
        return False
    return low <= value and (high is None or value <= high)


def grade_employee_band(truth: Any, pred: Any, truth_count: Any = None) -> str:
    """The same band (a lower bound of 1 read as 2); else an exact count, or a range whose both ends lie, inside the
    key's band; else the key's exact count inside the answer's band; else two exact counts within 5%; else bounds each
    within 1. An open band "10001+" holds any count of at least 10,001. An open answer ("181+") is right only when its
    lower bound lies inside the key's band, or at or above the key's open band. The key's
    exact count is `truth_count` when the set gives one (LinkedIn's member count beside its size band)."""
    t_band, p_band = _parse_band(truth), _parse_band(pred)
    if t_band is None:
        return "not_scoreable"
    if p_band is None:
        return "wrong"
    if _lower_two(t_band) == _lower_two(p_band):
        return "correct"
    # An open answer ("181+") is right only when its lower bound lies inside the key's band, or at or above the key's
    # open top band ("23001+" for "10001+"). The key's member count is not used for it: every count lies inside "1+".
    if p_band[1] is None:
        low = _lower_two(p_band)[0]
        t_low, t_high = _lower_two(t_band)
        inside = low <= t_high if t_high is not None else FIELDS["employee_band"]["open_band"]
        return "correct" if low >= t_low and inside else "wrong"
    p_exact = p_band[0] if p_band[0] == p_band[1] else None
    t_exact = int(truth_count) if truth_count is not None else t_band[0] if t_band[0] == t_band[1] else None
    open_band = FIELDS["employee_band"]["open_band"]
    if p_exact is not None and _in_band(p_exact, t_band, open_band):
        return "correct"
    # A narrower range inside the key's band ("2400-2500" for "1001-5000") claims no more than the band itself.
    if p_exact is None and p_band[1] is not None and all(_in_band(end, t_band, open_band) for end in p_band):
        return "correct"
    if t_exact is not None and _in_band(t_exact, p_band, True):
        return "correct"
    if p_exact is not None and t_exact is not None:
        return "correct" if abs(p_exact - t_exact) * 100 <= t_exact * 5 else "wrong"
    if None not in (*t_band, *p_band) and abs(t_band[0] - p_band[0]) <= 1 and abs(t_band[1] - p_band[1]) <= 1:
        return "correct"
    return "wrong"


def grade_founded_year(truth: Any, pred: Any) -> str:
    if truth is None or str(truth).strip() == "":
        return "not_scoreable"
    if pred is None or str(pred).strip() == "":
        return "wrong"
    try:
        return "correct" if int(truth) == int(pred) else "wrong"
    except (TypeError, ValueError):
        return "wrong"


def _linkedin_slug(raw: str | None) -> str:
    if not raw:
        return ""
    s = str(raw).strip()
    if "://" not in s:
        s = "https://" + s
    path = unquote(urlsplit(s).path).strip("/").rstrip(".").lower()
    parts = path.split("/")
    if len(parts) >= 2 and parts[0] in ("company", "school", "showcase"):
        return parts[1]
    return parts[-1] if parts else ""


def grade_linkedin_url(truth: str | None, pred: str | None, alternates: list[str] | None = None) -> str:
    """Right when the answer's page is the key's page or one of the key's accepted alternate pages."""
    t_slug = _linkedin_slug(truth)
    if not t_slug:
        return "not_scoreable"
    p_slug = _linkedin_slug(pred)
    if not p_slug:
        return "wrong"
    return "correct" if p_slug in {t_slug, *(_linkedin_slug(a) for a in alternates or [])} else "wrong"


def grade_row(truth: dict[str, Any], pred: dict[str, Any]) -> dict[str, str]:
    return {
        "hq": grade_hq(truth.get("hq"), pred.get("hq")),
        "industry": grade_industry(truth.get("industry"), pred.get("industry")),
        "employee_band": grade_employee_band(truth.get("employee_band"), pred.get("employee_band"), truth.get("employee_count")),
        "founded_year": grade_founded_year(truth.get("founded_year"), pred.get("founded_year")),
        "linkedin_url": grade_linkedin_url(truth.get("linkedin_url"), pred.get("linkedin_url"),
                                           truth.get("linkedin_url_alternates")),
    }


def wilson95(correct: int, total: int) -> tuple[float, float, float]:
    if total <= 0:
        return (0.0, 0.0, 0.0)
    z = 1.959963984540054
    p = correct / total
    denom = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denom
    half = (z * math.sqrt((p * (1 - p) + z * z / (4 * total)) / total)) / denom
    return (p, max(0.0, center - half), min(1.0, center + half))
