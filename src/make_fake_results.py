"""Synthetic results for testing the scoring and analysis pipeline without a GPU.

    GENAI_RESULTS=results_fake python -m src.make_fake_results
    GENAI_RESULTS=results_fake python -m src.score
    python -m src.analyze

Values are random and carry no experimental meaning.
"""
import json, os, random
from . import config as C

ACC = {"C1": 0.8, "C2": 0.75, "C3": 0.55, "C4": 0.77, "C5": 0.4}


def fake_output(task, cond, gold, rng, steps):
    right = rng.random() < ACC[cond] + (0.05 if task == "agnews" else 0)
    labels = C.AGNEWS_LABELS
    wrong = (str(int(gold) + rng.randint(1, 9)) if task == "gsm8k"
             else rng.choice([l for l in labels if l != gold]))
    ans = gold if right else wrong
    reasoning_ans = gold if (right or rng.random() < 0.4) else wrong
    reasoning = f"Step 1 ... step {steps or 2}. So the result is {reasoning_ans}."
    a_json = int(ans) if task == "gsm8k" else ans
    if cond == "C1":
        return f"{reasoning}\n{'Final answer' if task == 'gsm8k' else 'Answer'}: {ans}"
    if cond in {"C2", "C4"}:
        txt = json.dumps({"reasoning": reasoning, "answer": a_json})
        return txt if not (cond == "C2" and rng.random() < 0.05) else "Sure! " + txt
    if cond == "C3":
        return json.dumps({"answer": a_json, "reasoning": reasoning})
    return json.dumps({"answer": a_json})


def main():
    rng = random.Random(C.SEED)
    for task in C.TASKS:
        for model in C.MODELS:
            for cond in C.CONDITIONS:
                d = os.path.join(C.RESULTS_ROOT, task, model); os.makedirs(d, exist_ok=True)
                with open(os.path.join(d, f"{cond}.jsonl"), "w") as f:
                    for i in range(60):
                        steps = rng.randint(2, 7) if task == "gsm8k" else None
                        gold = str(rng.randint(5, 500)) if task == "gsm8k" else rng.choice(C.AGNEWS_LABELS)
                        raw = fake_output(task, cond, gold, rng, steps)
                        trunc = rng.random() < 0.02
                        f.write(json.dumps({
                            "example_id": f"{task}-test-{i}", "task": task, "input": f"synthetic input {i}", "model": model, "condition": cond,
                            "raw_output": raw[: len(raw) // 2] if trunc else raw,
                            "finish_reason": "length" if trunc else "stop",
                            "num_output_tokens": len(raw) // 4, "reasoning_tokens": len(raw) // 5,
                            "gold": gold, "steps": steps,
                        }) + "\n")
    print(f"Fake results written to {C.RESULTS_ROOT}")


if __name__ == "__main__":
    main()
