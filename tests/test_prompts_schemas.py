from src.prompts import build_messages, FORMAT_INSTRUCTIONS, TASK_INSTRUCTIONS
from src.schemas import get_schema, KEY_ORDER
from src.data import gsm8k_gold, gsm8k_steps


def test_prompts_differ_only_in_format_instruction():
    for task in TASK_INSTRUCTIONS:
        base = None
        for cond, fmt in FORMAT_INSTRUCTIONS[task].items():
            msgs = build_messages(task, cond, "EXAMPLE")
            stem = msgs[1]["content"].replace(fmt, "")
            base = base or (msgs[0]["content"], stem)
            assert (msgs[0]["content"], stem) == base


def test_c2_and_c4_prompts_identical():
    for task in FORMAT_INSTRUCTIONS:
        assert FORMAT_INSTRUCTIONS[task]["C2"] == FORMAT_INSTRUCTIONS[task]["C4"]


def test_schemas():
    assert get_schema("gsm8k", "C1") is None and get_schema("gsm8k", "C2") is None
    for task in ["gsm8k", "agnews"]:
        for cond, keys in KEY_ORDER.items():
            s = get_schema(task, cond)
            assert list(s["properties"]) == keys
            assert s["required"] == keys and s["additionalProperties"] is False
            assert "maxLength" not in s["properties"].get("reasoning", {})
        # answer field identical across C3, C4, C5
        assert len({str(get_schema(task, c)["properties"]["answer"]) for c in KEY_ORDER}) == 1


def test_gsm8k_gold_and_steps():
    sol = "He has 2+3=<<2+3=5>>5\nThen 5*2=<<5*2=10>>10\n#### 1,010"
    assert gsm8k_gold(sol) == "1010"
    assert gsm8k_steps(sol) == 2
