"""The demo page, on this computer only. Needs the optional install: uv sync --extra demo

The example was saved in data/cache/, so it works without internet. Other references are looked up
in OpenAlex, which receives only their titles.
"""

import sys
from dataclasses import astuple

from check_references import BIBLIOGRAPHY, TEXT

from citecheck.model import load_classifier
from citecheck.pipeline import check_text, missing_model, summary

INTRODUCTION = """# Citation checker
Does each cited paper exist, and does its abstract support the sentence that cites it?

**This tool makes mistakes, including on correct references. Every result needs a human check.**
It reads only the abstract: the full paper may say more.
"""
# In the order of the fields of pipeline.Row
HEADERS = [
    "Citation",
    "Sentence",
    "Existence",
    "Fields that differ",
    "Support",
    "Closest passage (not the reason for the label)",
    "Note",
]
WIDTHS = ["7%", "21%", "9%", "8%", "10%", "24%", "21%"]


def check(text: str, bibliography: str) -> tuple[str, list[tuple]]:
    rows = check_text(text, bibliography)
    return summary(rows), [astuple(row) for row in rows]


def main() -> None:
    if message := missing_model():
        sys.exit(message)
    import gradio as gr

    print("Loading the model, this can take a minute...", flush=True)
    load_classifier()

    with gr.Blocks(title="Citation checker", analytics_enabled=False) as page:
        gr.Markdown(INTRODUCTION)
        with gr.Row():
            text = gr.Textbox(TEXT.strip(), label="Text with [n] citations", lines=8)
            bibliography = gr.Textbox(BIBLIOGRAPHY.strip(), label="Bibliography", lines=8)
        button = gr.Button("Check", variant="primary")
        share = gr.Textbox(label="Share of this text", interactive=False)
        table = gr.Dataframe(
            headers=HEADERS,
            column_widths=WIDTHS,
            wrap=True,
            max_height=1500,  # show every row of the example without scrolling inside the table
            interactive=False,
            label="Results",
        )
        button.click(check, [text, bibliography], [share, table])
    page.launch(server_name="127.0.0.1", share=False)


if __name__ == "__main__":
    main()
