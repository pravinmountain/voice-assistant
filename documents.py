"""Read the pinned Hugging Face CSV and select English Transformers guides."""
import csv

from huggingface_hub import hf_hub_download

DATASET = "m-ric/huggingface_doc"
REVISION = "1b83935099b148190b6a9a9874b7e62a17fea889"
PREFIX = "huggingface/transformers/blob/main/docs/source/en/"
STARTER = {
    "quicktour.md", "pad_truncation.md", "peft.md", "quantization.md",
    "attention.md", "perplexity.md", "tasks/sequence_classification.md",
    "perf_train_gpu_one.md",
}


def clean_text(text):
    text = (text or "").strip()
    # These documents often start with the same long Markdown header.
    if text.startswith(("!--Copyright", "<!--Copyright")) and "-->" in text:
        text = text.split("-->", 1)[1]
    return text.replace("[[open-in-colab]]", "").strip()


def read_guides(path, all_guides=False):
    csv.field_size_limit(2_000_000)  # A few rows exceed Python's CSV default.
    with open(path, encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            source = (row["source"] or "").strip()
            if not source.startswith(PREFIX):
                continue
            name = source.removeprefix(PREFIX)
            if name.startswith("model_doc/"):
                continue
            if not all_guides and name not in STARTER:
                continue
            text = clean_text(row["text"])
            if text:
                yield name, text


def download_guides():
    return hf_hub_download(
        repo_id=DATASET, filename="huggingface_doc.csv",
        repo_type="dataset", revision=REVISION,
    )
