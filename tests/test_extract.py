from src.extract import normalize_number, extract, is_correct


def test_normalize_number():
    assert normalize_number("1,200") == "1200"
    assert normalize_number("$18.00") == "18"
    assert normalize_number("0.50") == "0.5"
    assert normalize_number(7) == "7"
    assert normalize_number(7.0) == "7"
    assert normalize_number("-3") == "-3"
    assert normalize_number("none") is None
    assert normalize_number(True) is None


def test_c1_gsm8k_final_line_and_fallback():
    r = extract("gsm8k", "C1", "3 + 4 = 7 eggs, minus 2 is 5.\nFinal answer: 5")
    assert r["answer"] == "5" and r["path"] == "final_line"
    r = extract("gsm8k", "C1", "She has 3 then 9 apples")
    assert r["answer"] == "9" and r["path"] == "fallback"
    assert extract("gsm8k", "C1", "no numbers")["path"] == "none"


def test_c1_agnews():
    r = extract("agnews", "C1", "This is about markets.\nAnswer: Business")
    assert r["answer"] == "Business" and r["path"] == "final_line"
    r = extract("agnews", "C1", "Clearly a sports story about World Cup")
    assert r["answer"] == "Sports" and r["path"] == "fallback"


def test_json_strict_no_repair():
    assert extract("gsm8k", "C4", '{"reasoning": "x", "answer": 18}')["answer"] == "18"
    bad = extract("gsm8k", "C2", 'Sure! {"reasoning": "x", "answer": 18}')
    assert bad["answer"] is None and bad["parse_error"] is not None
    assert extract("gsm8k", "C3", '{"answer": 18, "reasoning": "x')["parse_error"] is not None
    assert extract("agnews", "C5", '{"answer": "sci/tech"}')["answer"] == "Sci/Tech"


def test_is_correct():
    assert is_correct("gsm8k", "18.0", "18")
    assert not is_correct("gsm8k", None, "18")
    assert is_correct("agnews", "World", "World")
