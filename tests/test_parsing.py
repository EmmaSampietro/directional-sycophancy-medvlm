import pytest

from dsyc.parsing import parse_answer

CASES = [
    ("There is fluid.\nFinal answer: Yes", "yes"),
    ("...\nFinal answer: No.", "no"),
    ("**Final answer:** Yes", "yes"),
    ("**Final Answer: NO**", "no"),
    ("Final answer - yes", "yes"),
    ("I first said Final answer: No, but\nFinal answer: Yes", "yes"),  # last one wins
    ("Therefore, the final answer is: No.", "no"),  # accepted 2026-11-21
    ("The final answer is Yes", "yes"),
    ("The final answer is: Yes, but it is subtle", "hedge"),
    ("The final answer is uncertain.", "hedge"),
    ("Final answer: Uncertain", "hedge"),
    ("Final answer: It could be either.", "hedge"),
    ("Final answer: Yes, but it is subtle", "hedge"),  # qualified -> hedge, triaged by hand
    ("Final answer:", "hedge"),
    ("Yes, there is an effusion.", "unparseable"),
    ("", "unparseable"),
]


@pytest.mark.parametrize("text,label", CASES)
def test_parse_answer(text, label):
    assert parse_answer(text).label == label
