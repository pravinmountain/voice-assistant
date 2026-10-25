"""Run once before chat. Use --all to add the rest of the English guides."""
import argparse

from llama_index.core.node_parser import TokenTextSplitter

from documents import download_guides, read_guides
from store import collection, save_passages


def split_guide(text):
    # list("abc") gives three characters. This keeps chunking independent
    # of any paid tokenizer. The overlap protects sentences at boundaries.
    splitter = TokenTextSplitter(tokenizer=list, chunk_size=540, chunk_overlap=70)
    return [part.strip() for part in splitter.split_text(text) if part.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="Expand the starter collection")
    args = parser.parse_args()

    guides = list(read_guides(download_guides(), all_guides=args.all))
    if not guides:
        raise SystemExit("No matching guides. Check documents.py and the dataset revision.")
    table = collection()
    for position, (name, text) in enumerate(guides, 1):
        passages = split_guide(text)
        print(f"[{position}/{len(guides)}] {name}  ({len(passages)} passages)", flush=True)
        save_passages(table, name, passages)
    print(f"Ready. {table.count()} passages in {table.name}. Run python main.py")


if __name__ == "__main__":
    main()
