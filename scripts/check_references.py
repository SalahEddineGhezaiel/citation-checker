"""Show Stage 1 on a small sample. Run it twice: the second run makes no network calls."""

from unittest.mock import patch

from citecheck import lookup
from citecheck.matching import check_citations
from citecheck.references import parse_entry, split_bibliography

TEXT = """
High-dimensional data can be shown as a map [1]. Residual connections make very deep networks
trainable [2, 3]. Most models are trained with Adam [4]. Microbes have feelings [5], as a website
says [6]. This last marker has no entry [8].
"""

# 1 and 2 are correct, 3 has a wrong year, 4 an altered title, 5 is invented, 6 is not a paper.
BIBLIOGRAPHY = """
[1] van der Maaten L, Hinton G. Visualizing data using t-SNE. J Mach Learn Res. 2008;9:2579-605.
[2] K. He, X. Zhang, S. Ren, and J. Sun, "Deep residual learning for image recognition," in Proc.
    CVPR, 2016, pp. 770-778.
[3] LeCun, Y., Bengio, Y., & Hinton, G. (2018). Deep learning. Nature, 521, 436-444.
[4] Kingma, D. P., & Ba, J. (2015). Adam: A method for convex optimization. ICLR.
[5] Doe, J. & Roe, R. Quantum sentiment drift in alpine microbiomes. Nature 12, 34-56 (2021).
[6] OpenAI website, https://openai.com
"""


def main() -> None:
    print("Entries as we read them")
    for number, text in split_bibliography(BIBLIOGRAPHY).items():
        entry = parse_entry(text)
        fields = (entry.title, ", ".join(entry.authors), entry.year) if entry else ("unreadable",)
        print(f"  [{number}]", *fields, sep=" | ")

    with patch("citecheck.lookup.urlopen", wraps=lookup.urlopen) as network:
        results = check_citations(TEXT, BIBLIOGRAPHY)

    print("Result for each citation")
    for citation, result in results:
        details = ", ".join(result.mismatched) or result.reason
        words = len(result.abstract.split()) if result.abstract else 0
        print(f"  [{citation.number}] {result.verdict:13} {details} (abstract: {words} words)")
    print("Network calls:", network.call_count)


if __name__ == "__main__":
    main()
