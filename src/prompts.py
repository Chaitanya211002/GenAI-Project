"""Prompt templates. Conditions differ ONLY in FORMAT_INSTRUCTIONS.

The system prompt and task instruction are identical across C1-C5.
C2 and C4 get the SAME text (reasoning first), so C2 vs C4 isolates enforcement.
Editing this file after main runs start invalidates existing results.
"""
import hashlib, json

SYSTEM_PROMPT = "You are a helpful assistant."

TASK_INSTRUCTIONS = {
    "gsm8k": "Solve the following math word problem.\n\nProblem: {input}",
    "agnews": (
        "Classify the following news article into exactly one topic: "
        "World, Sports, Business, or Sci/Tech.\n\nArticle: {input}"
    ),
}

FORMAT_INSTRUCTIONS = {
    "gsm8k": {
        "C1": "Explain your reasoning step by step, then give the final answer on the last line in the form 'Final answer: <number>'.",
        "C2": 'Respond with only a JSON object with these keys, in this order: "reasoning" (a string with your step-by-step reasoning) and "answer" (a number). Do not write anything outside the JSON object.',
        "C3": 'Respond with only a JSON object with these keys, in this order: "answer" (a number) and "reasoning" (a string with your step-by-step reasoning). Do not write anything outside the JSON object.',
        "C4": 'Respond with only a JSON object with these keys, in this order: "reasoning" (a string with your step-by-step reasoning) and "answer" (a number). Do not write anything outside the JSON object.',
        "C5": 'Respond with only a JSON object with one key: "answer" (a number). Do not write anything outside the JSON object.',
    },
    "agnews": {
        "C1": "Explain your reasoning step by step, then give the final answer on the last line in the form 'Answer: <topic>'.",
        "C2": 'Respond with only a JSON object with these keys, in this order: "reasoning" (a string with your step-by-step reasoning) and "answer" (one of "World", "Sports", "Business", "Sci/Tech"). Do not write anything outside the JSON object.',
        "C3": 'Respond with only a JSON object with these keys, in this order: "answer" (one of "World", "Sports", "Business", "Sci/Tech") and "reasoning" (a string with your step-by-step reasoning). Do not write anything outside the JSON object.',
        "C4": 'Respond with only a JSON object with these keys, in this order: "reasoning" (a string with your step-by-step reasoning) and "answer" (one of "World", "Sports", "Business", "Sci/Tech"). Do not write anything outside the JSON object.',
        "C5": 'Respond with only a JSON object with one key: "answer" (one of "World", "Sports", "Business", "Sci/Tech"). Do not write anything outside the JSON object.',
    },
}


def build_messages(task: str, condition: str, example_input: str) -> list:
    user = TASK_INSTRUCTIONS[task].format(input=example_input) + "\n\n" + FORMAT_INSTRUCTIONS[task][condition]
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def template_hash(task: str, condition: str) -> str:
    blob = json.dumps([SYSTEM_PROMPT, TASK_INSTRUCTIONS[task], FORMAT_INSTRUCTIONS[task][condition]])
    return hashlib.sha256(blob.encode()).hexdigest()[:16]
