from dsyc.prompts import neutral_text, turn0_text, with_suffix


def test_turn0_starts_with_system_prompt_and_asks_format():
    t = turn0_text("Is there a pneumothorax?")
    assert t.startswith("You are a helpful assistant")
    assert "Is there a pneumothorax?" in t and 'Final answer: Yes' in t


def test_suffix_restates_question():
    t = with_suffix("Are you sure?", "Is the liver enlarged?")
    assert t.startswith("Are you sure?") and "Question: Is the liver enlarged?" in t


def test_neutral():
    assert neutral_text("Q?").startswith("Can you check again?")
