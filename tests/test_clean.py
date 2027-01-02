import pytest

from citecheck.clean import clean


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("X causes Y (12).", "X causes Y."),
        ("X [3, 4] causes Y [5-7].", "X causes Y."),
        ("Shown before (Smith et al., 2019).", "Shown before."),
        ("Shown before (Ilgen et al. 2017; Shipton 2006a).", "Shown before."),
        ("Shown (see Smith & Lee, 2019a, b).", "Shown."),
        ("Shown (Diener, 2000, p. 34) and (Kirk & Miller, 1986: 14).", "Shown and."),
        ("Gibbard et al. (2021, 2022) agree.", "Gibbard et al. agree."),
        ("Dang et al. [12] discuss it.", "Dang et al. discuss it."),
        # numbers glued to a word
        ("high affinity26 binding", "high affinity binding"),
        ("in geochemistry27-29, we", "in geochemistry, we"),
        ("in that period.8", "in that period."),
        ("Lee et al.10 found", "Lee et al. found"),
        ("the charges¹³, then", "the charges, then"),
    ],
)
def test_markers_are_removed(raw, expected):
    assert clean(raw) == expected


@pytest.mark.parametrize(
    "token",
    ["CO2", "SARS-CoV-2", "COVID-19", "STAT3", "p53", "GPT-2", "CRISPR-Cas9", "MoS2", "cm-2"]
    + ["nsp14", "miRNA205", "A3(2)", "figure2", "cm³", "data19"],
)
def test_names_and_units_keep_their_numbers(token):
    for text in (f"We use {token} here.", f"We use {token}.", f"We use {token}, then stop"):
        assert clean(text) == text


@pytest.mark.parametrize(
    "text",
    [
        "It rose (30%) in most cases (Fig. 4).",
        "The value (n = 20) follows from Eq. (3).",
        "It began later (in March 2019).",
        "It began later (March 2019).",
        "A ratio of alpha2.5 was used.",
    ],
)
def test_values_are_kept(text):
    assert clean(text) == text


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("HO radi- cals", "HO radicals"),
        ("a contribu- tion", "a contribution"),
        ("the dif- ference", "the difference"),
        ("peri- and postnatal", "peri- and postnatal"),
        ("single- or double-blind", "single- or double-blind"),
        ("pro- and anti-viral", "pro- and anti-viral"),
        ("domain- specific", "domain- specific"),
        ("brain- targeted", "brain- targeted"),
        ("medium- sized", "medium- sized"),
        ("inner- city", "inner- city"),
        ("twenty- five", "twenty- five"),
        # known limit: a real break that is left alone because it could be a compound
        ("spec- troscopy", "spec- troscopy"),
    ],
)
def test_line_break_hyphens(raw, expected):
    assert clean(raw) == expected


def test_garbled_characters_are_repaired():
    assert clean("Cohen's Œ∫ by M√∏ller") == "Cohen's κ by Møller"


def test_correct_characters_are_kept():
    text = "Cohen's κ by Møller – “good” ≥ 5 µm"
    assert clean(text) == text
