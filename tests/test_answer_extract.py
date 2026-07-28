from ts_ptq.answer_extract import extract_final_answer, is_correct, normalize_answer


def test_normalize_gsm8k_hash_answer():
    assert normalize_answer("reasoning\n#### 1,234") == "1234"


def test_extract_final_number():
    assert extract_final_answer("The result is 4.0") == "4"


def test_is_correct_numeric_string():
    assert is_correct("answer: 42", "#### 42") is True

