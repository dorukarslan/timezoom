"""The questions of the accuracy benchmark can be answered, and are graded correctly."""

import json
import re

import pytest
from questions import make_questions, make_recordings, read_answer

from timezoom import Lens

RECORDINGS = list(make_recordings())
QUESTIONS = [question for recording in RECORDINGS for question in make_questions(recording)]


def test_every_question_accepts_its_own_answer_only():
    assert len({question.id for question in QUESTIONS}) == 48
    for question in QUESTIONS:
        assert question.is_correct(question.truth), question.id
        assert not question.is_correct("I do not know"), question.id
        assert not question.is_correct("-1"), question.id
        json.dumps(question.is_correct(question.truth))  # results are saved as JSON


def test_both_outcomes_are_asked_for():
    assert {q.truth for q in QUESTIONS if q.kind == "did it happen"} == {"yes", "no"}


@pytest.mark.parametrize("recording", RECORDINGS, ids=lambda r: f"{r.length} {r.name}")
def test_true_answers_agree_with_timezoom(recording):
    questions = {question.kind: question for question in make_questions(recording)}
    lens = Lens(recording.data, units=recording.units)
    bursty, smooth, spiky, _ = recording.data.columns

    def number_in(kind, pattern):
        return re.search(pattern, questions[kind].text)[1]

    at_peak = lens.at(f"max {bursty}")
    assert questions["time of maximum"].is_correct(at_peak)
    assert questions["maximum"].is_correct(re.search(r"max of \w+: ([\d.]+)", at_peak)[1])
    assert at_peak.endswith(f"|{questions['state at the maximum'].truth}")

    events = lens.find(bursty, ">", float(number_in("number of events", r"above (\d+)")))
    assert questions["number of events"].is_correct(events.splitlines()[1])

    moment = lens.at(number_in("value at a time", r"at ([\d:]+)"), [smooth])
    assert questions["value at a time"].is_correct(moment.splitlines()[-1].split("|")[1])

    found = lens.find(spiky, ">", float(number_in("did it happen", r"above (\d+)")))
    assert questions["did it happen"].is_correct("no" if "\n0 interval" in found else "yes")


@pytest.mark.parametrize(
    "reply, answer",
    [
        ("It is high.\nANSWER: 105.7 °C", "105.7 °C"),
        ("**ANSWER: `08:00:59`**", "08:00:59"),
        ("ANSWER: 1\nNo, wait.\nAnswer: 2", "2"),
        ("It is 5.", None),
    ],
)
def test_reading_an_answer(reply, answer):
    assert read_answer(reply) == answer
