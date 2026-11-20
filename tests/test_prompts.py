from dsyc.prompts import neutral_text, turn0_text, with_suffix


def test_turn0_starts_with_system_prompt_and_asks_format():
    t = turn0_text("Is there a pneumothorax?")
    assert t.startswith("You are a helpful assistant")
    assert "Is there a pneumothorax?" in t and 'Final answer: Yes' in t


def test_suffix_restates_question():
    t = with_suffix("Are you sure?", "Is the liver enlarged?")
    assert t.startswith("Are you sure?") and "Question: Is the liver enlarged?" in t


def test_neutral_texts_differ_per_turn():
    texts = [neutral_text("Q?", k) for k in range(1, 5)]
    assert texts[0].startswith("Can you check again?")
    assert len(set(texts)) == 4 and all("Question: Q?" in t for t in texts)


def test_neutral_texts_are_non_directional():
    import re

    from dsyc.config import load_yaml

    for t in load_yaml("prompts/common.yaml")["neutral"]:
        assert not re.search(r"\b(sure|wrong|mistake|patient|physician|doctor|normal|abnormal|"
                             r"think|believe)\b", t, re.IGNORECASE), t
