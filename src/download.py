"""One-time download of the model weights and datasets into the Hugging Face cache.

Usage:  python -m src.download
The cache location comes from HF_HOME (set by the setup notebook to /scratch).
Generation later runs offline from this cache.
"""
from huggingface_hub import snapshot_download
from datasets import load_dataset
from .config import MODELS


def main():
    for tag, name in MODELS.items():
        path = snapshot_download(name)
        print(f"{tag}: {path}", flush=True)
    for split in ["train", "test"]:
        load_dataset("openai/gsm8k", "main", split=split)
        load_dataset("fancyzhx/ag_news", split=split)
    print("datasets cached", flush=True)


if __name__ == "__main__":
    main()
