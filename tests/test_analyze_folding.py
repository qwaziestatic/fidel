"""scripts/analyze_folding.py shows the native-speaker review only for the examples it covers."""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "analyze_folding.py"


@pytest.fixture(scope="module")
def folding():
    spec = importlib.util.spec_from_file_location("analyze_folding", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_review_covers_both_example_lists(folding):
    assert len(folding.REVIEWED_IDS) == 2 * folding.N_EXAMPLES
    assert len(set(folding.REVIEWED_IDS)) == len(folding.REVIEWED_IDS)


def test_review_shown_for_reviewed_examples(folding):
    lines = folding.review_lines(list(folding.REVIEWED_IDS))
    assert lines == folding.REVIEW
    text = " ".join(lines)
    assert "Dagim Tsegaye Israel (project maintainer, native Amharic speaker)" in text
    assert "Leul" not in text
    assert any("In these 30 examples, folding never merged" in line for line in lines)


@pytest.mark.parametrize(
    "change",
    [
        lambda ids: ids[:-1],  # one fewer
        lambda ids: [*ids[1:], ids[0]],  # same ids, different order
        lambda ids: [*ids[:-1], -1],  # one different id
    ],
)
def test_review_withheld_for_other_examples(folding, change):
    lines = folding.review_lines(change(list(folding.REVIEWED_IDS)))
    assert lines != folding.REVIEW
    assert any("need a new review" in line for line in lines)


def test_markdown_keeps_only_marked_hard_breaks(folding):
    br = folding.BR
    text = folding.markdown(
        ["# Title   ", "", f"1. **query **{br}   rank 3 → 1 \t{br}   words: a→b  ", "end  "]
    )
    assert text == "# Title\n\n1. **query **  \n   rank 3 → 1  \n   words: a→b\nend\n"


def test_markdown_output_is_stable_under_the_whitespace_hook(folding):
    """Mimic pre-commit's trailing-whitespace with --markdown-linebreak-ext=md: no change."""
    br = folding.BR
    text = folding.markdown(["a  ", f"b{br}c", "", f"{br}d", "e  "])
    for line in text.split("\n"):
        stripped = line.rstrip()
        assert line in (stripped, stripped + "  ")
        if line != stripped:
            assert line.endswith("  ") and not line.endswith("   ") and stripped
    assert text.endswith("\n") and not text.endswith("\n\n")
