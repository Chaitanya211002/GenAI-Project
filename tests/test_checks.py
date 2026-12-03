from src.checks import emitted_keys, key_order_ok, consistency


def test_key_order_reads_raw_order():
    assert emitted_keys('{"reasoning": "a", "answer": 1}') == ["reasoning", "answer"]
    assert key_order_ok("C4", '{"reasoning": "a", "answer": 1}') is True
    assert key_order_ok("C4", '{"answer": 1, "reasoning": "a"}') is False
    assert key_order_ok("C3", '{"answer": 1, "reasoning": "a"}') is True
    assert key_order_ok("C3", "not json") is None
    assert key_order_ok("C1", '{"answer": 1}') is None


def test_consistency_gsm8k():
    assert consistency("gsm8k", {"answer": 12, "reasoning": "3*4 = 12"}) == "consistent"
    assert consistency("gsm8k", {"answer": 10, "reasoning": "3*4 = 12"}) == "inconsistent"
    assert consistency("gsm8k", {"answer": 10, "reasoning": "it is obvious"}) == "no_extractable"
    assert consistency("gsm8k", {"answer": 10}) == "na"
    assert consistency("gsm8k", None) == "na"


def test_consistency_agnews():
    assert consistency("agnews", {"answer": "Sports", "reasoning": "about a football match, so Sports"}) == "consistent"
    assert consistency("agnews", {"answer": "World", "reasoning": "This is Business news"}) == "inconsistent"
    assert consistency("agnews", {"answer": "World", "reasoning": "hard to say"}) == "no_extractable"
