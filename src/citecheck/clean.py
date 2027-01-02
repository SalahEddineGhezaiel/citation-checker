"""Clean a citing sentence: repair characters, remove citation markers, rejoin broken words.

Every rule is fixed by hand and learns nothing from the data, so it cannot leak between folds.
When a rule is unsure, it leaves the text unchanged.
"""

import calendar
import re

# Digits (normal or superscript), then more of them in a list or range: "26", "27-29", "11,12"
_NUMBERS = r"[\d¹²³⁰⁴-⁹]{1,3}(?:\s*[,;–−-]\s*[\d¹²³⁰⁴-⁹]{1,3})*"
_BRACKETS = r"(?<!\w)\({0}\)|\[{0}\]"

# "(12)", "[3, 4]", "(refs. 5-7)", but not "Eq. (3)" or "A3(2)"
_NUMERIC_MARKER = re.compile(
    r"(?<!Eq\. )(?<!Eqs\. )(?<!eq\. )(?<!eqs\. )(?<!quation )(?<!quations )(?:"
    + _BRACKETS.replace("{0}", r"\s*(?:[Rr]efs?\.?\s*)?" + _NUMBERS + r"\s*")
    + ")"
)

# "affinity26", "period.8", "al.10", "geochemistry27-29". Only after a lowercase word of 5+ letters
# or "al", so CO2, STAT3, p53, MoS2 and cm-2 are never touched.
# shortcut: short words ("data19") keep their number, and a lowercase name such as "caspase3" loses
# it; upgrade to a list of scientific names if this matters.
_GLUED_NUMBER = re.compile(
    r"(?<!\w)(?P<word>[a-z]{5,}|al)(?P<punct>[)\"”'’]?[.,]?)"
    + _NUMBERS
    + r"(?=[\s.,;:)\]\"”'’]|$)(?![.,]\d)"
)
_NUMBERED_THING = re.compile(
    r"(?:figure|table|section|equation)s?|chapter|phase|stage|grade|level|group|class|version"
)

# Author-year markers: "(Smith et al., 2019)", "(Ilgen et al. 2017; Shipton 2006a)", "(2018)"
_PARENTHESES = re.compile(r"\(([^()]*)\)|\[([^\[\]]*)\]")
_YEARS = re.compile(
    r"(?:^|[\s,]+)(?:19|20)\d\d[a-z]?(?:\s*,\s*(?:(?:19|20)\d\d)?[a-z]?)*"
    r"(?:\s*(?:,\s*pp?\.?|:(?:\s*pp?\.)?)\s*\d+)?$"  # page: ", p. 34" or ": 14"
)
_LEAD_IN = re.compile(r"^(?:see also|see|e\.g\.|cf\.|reviewed in|reviewed by)[\s,]*", re.I)
_LOWERCASE_IN_NAMES = re.compile(r"et|al\.?|and|&|de|da|di|du|la|le|van|von|der|den")
_MONTHS = set(calendar.month_name[1:])

# "radi- cals": joined only if the second half is a word ending or the first half a word beginning.
# shortcut: other breaks ("spec- troscopy") stay split, because telling them from
# "domain- specific" needs a dictionary; add one if broken words turn out to matter.
_BROKEN_WORD = re.compile(r"\b([a-z]{2,})[-‐]\s+([a-z]{2,})\b")
# None of these is a word on its own ("sized", "city" and "five" are, so they are not listed).
_WORD_ENDING = re.compile(
    r"[cnprs]?[ts]ions?|ments?|(?:t?iv|i?bil|abil)?ity|ities|t?ive|ence|ance|ous|ness|ly|ings?|"
    r"l?i[sz]ed|ating|cals?|cally|ular|m?ics|ogy|apy|istry"
)
_WORD_BEGINNING = re.compile(r"com|con|de|dif|dis|em|en|ob|pro|re|sub|suc|sup")
_LINKING_WORDS = {"and", "or", "to", "nor", "but", "than"}


def repair_characters(text: str) -> str:
    """Undo UTF-8 bytes that were read as Mac Roman ("Œ∫" -> "κ"). Correct text is unchanged."""

    def repair(match: re.Match) -> str:
        try:
            return match[0].encode("mac_roman").decode("utf-8")
        except UnicodeError:
            return match[0]

    return re.sub(r"[^\x00-\x7f]+", repair, text)


def _is_author_year(content: str) -> bool:
    for part in content.split(";"):
        part = _LEAD_IN.sub("", part.strip())
        years = _YEARS.search(part)
        if years is None:
            return False
        names = part[: years.start()].replace(",", " ").split()
        if any(n in _MONTHS or re.search(r"\d", n) for n in names):
            return False
        if not all(n[0].isupper() or _LOWERCASE_IN_NAMES.fullmatch(n) for n in names):
            return False
    return True


def remove_glued_numbers(text: str) -> str:
    def remove(match: re.Match) -> str:
        if _NUMBERED_THING.fullmatch(match["word"]):
            return match[0]
        return match["word"] + match["punct"]

    return _GLUED_NUMBER.sub(remove, text)


def remove_markers(text: str) -> str:
    text = _NUMERIC_MARKER.sub("", text)
    text = _PARENTHESES.sub(lambda m: "" if _is_author_year(m[1] or m[2] or "") else m[0], text)
    return remove_glued_numbers(text)


def join_broken_words(text: str) -> str:
    def join(match: re.Match) -> str:
        first, second = match.groups()
        if second in _LINKING_WORDS:  # "peri- and postnatal": a shared ending, not a broken word
            return match[0]
        if _WORD_BEGINNING.fullmatch(first) or _WORD_ENDING.fullmatch(second):
            return first + second
        return match[0]

    return _BROKEN_WORD.sub(join, text)


def clean(text: str) -> str:
    text = join_broken_words(remove_markers(repair_characters(text)))
    text = re.sub(r"\s+", " ", text).strip()
    return re.sub(r" ([.,;:])(?=\s|$)", r"\1", text)  # "cells ." after a marker was removed
