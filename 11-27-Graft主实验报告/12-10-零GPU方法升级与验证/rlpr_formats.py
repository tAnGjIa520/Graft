"""Development-only normalizers for typed, anchored RLPR answers."""
from decimal import Decimal
import re

from probe import final_tag

NUMBER = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:e[+-]?\d+)?"
NUMBER_UNIT = re.compile(rf"({NUMBER})\s*([a-z]+(?:/[a-z]+)?)?", re.I)
UNIT_GROUPS = {
    "count": {"": "1", "units": "1", "unit": "1", "photons": "1", "photon": "1"},
    "time": {"s": "1", "second": "1", "seconds": "1", "month": "2629800",
             "months": "2629800", "year": "31557600", "years": "31557600"},
    "molarity": {"m": "1"},
}


def clean(text):
    text = text.strip().replace(r"\,", " ").replace("−", "-")
    text = re.sub(r"\\text\{([^{}]+)\}", r"\1", text)
    text = re.sub(r"\\times\s*10\^\{?([+-]?\d+)\}?", r"e\1", text)
    text = re.sub(r"(?<=\d)\s+(?=e[+-]?\d)", "", text)
    for left, right in ((r"\(", r"\)"), (r"\[", r"\]"), ("$$", "$$"), ("$", "$")):
        if text.startswith(left) and text.endswith(right):
            text = text[len(left):-len(right)].strip()
            break
    text = re.sub(r"^\\boxed\{([^{}]+)\}$", r"\1", text)
    text = re.sub(r"^\$([^$]+)\$\s+([a-zA-Z]+)$", r"\1 \2", text)
    return text.casefold().strip()


def scalar(text, kind):
    match = NUMBER_UNIT.fullmatch(clean(text))
    if not match:
        return None
    unit = (match[2] or "").lower()
    scales = UNIT_GROUPS[kind]
    if unit not in scales:
        return None
    return Decimal(match[1].replace(",", ""))*Decimal(scales[unit])


def typed_match(output, reference, kind, *, absolute=Decimal(0), relative=Decimal(0)):
    answer = final_tag(output)
    lhs = scalar(answer, kind) if answer is not None else None
    rhs = scalar(reference, kind)
    if lhs is None or rhs is None:
        return False
    return abs(lhs-rhs) <= max(absolute, relative*abs(rhs))
