import glob, json, os


def load_results(root: str) -> list:
    """Read every {task}/{model}/{condition}.jsonl under root."""
    rows = []
    for path in sorted(glob.glob(os.path.join(root, "*", "*", "*.jsonl"))):
        with open(path) as f:
            rows.extend(json.loads(line) for line in f if line.strip())
    return rows
