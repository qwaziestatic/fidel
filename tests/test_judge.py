import json

import pytest

from fidel.eval import judge as J
from fidel.llm import LLMClient, LLMError


class Fake:
    def __init__(self, reply):
        self.reply = reply
        self.calls = []

    def __call__(self, model, prompt, config):
        self.calls.append((prompt, config))
        return json.dumps(self.reply)


def grader(reply, tmp_path):
    fake = Fake(reply)
    return LLMClient("judge-1", fake, cache_dir=tmp_path, sleep=lambda s: None), fake


def test_judge_prompt_and_reply(tmp_path):
    reply = {
        "faithfulness_reason": "All supported.",
        "faithfulness": 5,
        "correctness_reason": "Matches.",
        "correctness": "Partly correct",
    }
    c, fake = grader(reply, tmp_path)
    out = J.judge(c, "ጥያቄ?", "መልስ", "[1] ርዕስ\nጽሑፍ", "መልስ [1]።")
    assert out == {
        "faithfulness": 5,
        "faithfulness_reason": "All supported.",
        "correctness": "partly correct",
        "correctness_reason": "Matches.",
        "source": "judge",
    }
    prompt, config = fake.calls[0]
    assert "Reference answer:\nመልስ" in prompt and "[1] ርዕስ" in prompt
    assert config["temperature"] == 0 and config["schema"] == J.SCHEMA
    assert J.is_cached(c, "ጥያቄ?", "መልስ", "[1] ርዕስ\nጽሑፍ", "መልስ [1]።")


def test_unanswerable_question_has_no_reference(tmp_path):
    reply = {"faithfulness": 1, "correctness": "wrong"}
    c, fake = grader(reply, tmp_path)
    J.judge(c, "ጥያቄ?", None, "[1] ርዕስ\nጽሑፍ", "መልስ")
    assert J.NO_REFERENCE in fake.calls[0][0]


@pytest.mark.parametrize(
    "reply",
    [{"faithfulness": 7, "correctness": "correct"}, {"faithfulness": 3, "correctness": "meh"}, {}],
)
def test_bad_grades_rejected(tmp_path, reply):
    c, _ = grader(reply, tmp_path)
    with pytest.raises(LLMError):
        J.judge(c, "q", "a", "p", "x")


def test_rule_grade_for_refusals():
    assert J.rule_grade(answerable=False)["correctness"] == "correct"
    wrong = J.rule_grade(answerable=True)
    assert wrong["correctness"] == "wrong" and wrong["faithfulness"] is None
    assert wrong["source"] == "rule"


def test_grades_match_the_hand_grade_scale():
    from fidel.eval.answers import GRADES

    assert J.GRADES == GRADES == ("correct", "partly correct", "wrong")
    assert len(J.prompt_sha256()) == 64
