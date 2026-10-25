"""Measure how often a known guide appears among the top retrieved passages."""
import argparse

import store
from settings import EMBEDDING_MODEL, TOP_K

CASES = [
    ("How does padding handle sequences of different lengths?", "pad_truncation.md"),
    ("What is parameter-efficient fine-tuning with PEFT?", "peft.md"),
    ("How can I load a quantized model in 4 bits?", "quantization.md"),
    ("What is perplexity for language models?", "perplexity.md"),
    ("How do I classify positive and negative movie reviews?", "tasks/sequence_classification.md"),
]


def ragas_recall(found, expected):
    import asyncio
    from ragas.dataset_schema import SingleTurnSample
    from ragas.metrics import IDBasedContextRecall

    sample = SingleTurnSample(retrieved_context_ids=found, reference_context_ids=[expected])
    metric = IDBasedContextRecall()
    return asyncio.run(metric.single_turn_ascore(sample))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ragas", action="store_true", help="Use optional Ragas ID recall")
    args = parser.parse_args()
    total = 0
    for question, expected in CASES:
        found = [item["source"] for item in store.search(question)]
        score = ragas_recall(found, expected) if args.ragas else int(expected in found)
        total += score
        print("HIT " if score else "MISS", question)
        print("     Expected", expected, "| Retrieved", ", ".join(found))
    print(f"{EMBEDDING_MODEL} | Guide recall@{TOP_K} = {total / len(CASES):.0%}")


if __name__ == "__main__":
    main()
