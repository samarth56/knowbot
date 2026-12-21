"""Basic RAG evaluation on the sample documents.

    python evaluate.py          retrieval and similarity filter (no API key)
    python evaluate.py --llm    also run the full workflow with Gemini
"""
import argparse
import os
from pathlib import Path

from knowbot.config import GEMINI_MODEL, RELEVANCE_THRESHOLD, TOP_K
from knowbot.graph import NO_ANSWER, build_graph
from knowbot.store import DocumentStore, load_embeddings

PDF, TXT = "python_interview_prep.pdf", "leave_policy.txt"

# (question, expected file, expected page, text a correct answer contains)
IN_SCOPE = [
    ("Explain decorators with an example", PDF, 1, "function"),
    ("What does functools.wraps do?", PDF, 1, "name"),
    ("Why do generators save memory?", PDF, 2, "sequence"),
    ("How do I process a huge file without loading it all?", PDF, 2, "generator"),
    ("What is the GIL?", PDF, 3, "thread"),
    ("How should I speed up CPU-bound code?", PDF, 3, "multiprocessing"),
    ("Difference between shallow and deep copy?", PDF, 4, "nested"),
    ("Can a list be a dictionary key?", PDF, 4, "cannot"),
    ("How many vacation days do I get?", TXT, None, "24"),
    ("When do carried over days expire?", TXT, None, "31 march"),
    ("When do I need a doctor's note?", TXT, None, "three"),
    ("How long is parental leave?", TXT, None, "16"),
]
OUT_OF_SCOPE = [
    "What is quantum computing?",
    "Who won the 2018 football World Cup?",
    "How do I bake sourdough bread?",
    "What is the capital of Australia?",
    "Explain photosynthesis",
    # Close to the documents, but not answered by them:
    "How do I install Django?",
    "What is the company's dental insurance plan?",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--llm", action="store_true", help="also evaluate answers")
    use_llm = parser.parse_args().llm
    if use_llm and not os.getenv("GOOGLE_API_KEY"):
        parser.error("--llm needs GOOGLE_API_KEY")

    store = DocumentStore(load_embeddings())
    for name in (PDF, TXT):
        store.add(name, (Path(__file__).parent / "samples" / name).read_bytes())

    print(f"top_k={TOP_K} threshold={RELEVANCE_THRESHOLD}\n")
    hits = 0
    reciprocal_ranks = 0.0
    for question, name, page, _ in IN_SCOPE:
        results = store.search(question, TOP_K)
        rank = next((i for i, (doc, score) in enumerate(results, start=1)
                     if score >= RELEVANCE_THRESHOLD
                     and (doc.metadata["source"], doc.metadata["page"]) == (name, page)), None)
        hits += rank is not None
        reciprocal_ranks += 1 / rank if rank else 0
        print(f"  rank={rank or '-'} top={results[0][1]:.2f}  {question}")
    filtered = 0
    for question in OUT_OF_SCOPE:
        top = store.search(question, 1)[0][1]
        filtered += top < RELEVANCE_THRESHOLD
        print(f"  {'filtered' if top < RELEVANCE_THRESHOLD else 'to LLM  '} top={top:.2f}  {question}")

    print(f"\nHit rate@{TOP_K}: {hits}/{len(IN_SCOPE)}")
    print(f"MRR: {reciprocal_ranks / len(IN_SCOPE):.2f}")
    print(f"Out-of-scope stopped before the LLM: {filtered}/{len(OUT_OF_SCOPE)}")

    if use_llm:
        from knowbot.llm import load_model

        # One fixed model, without the app's fallback, so scores belong to it.
        llm = load_model(GEMINI_MODEL, os.environ["GOOGLE_API_KEY"], max_retries=4)
        questions = [q for q, *_ in IN_SCOPE] + OUT_OF_SCOPE
        results = build_graph(store, llm).batch(
            [{"question": q} for q in questions], config={"max_concurrency": 4}
        )
        answers = [r["answer"] for r in results]
        correct = [expected in answer.lower()
                   for (*_, expected), answer in zip(IN_SCOPE, answers)]
        rejected = [answer == NO_ANSWER for answer in answers[len(IN_SCOPE):]]
        for question, answer, passed in zip(questions, answers, correct + rejected):
            if not passed:
                print(f"\nFAILED: {question}\n{answer}")
        print(f"\nModel: {GEMINI_MODEL}")
        print(f"Answers containing the expected fact: {sum(correct)}/{len(correct)}")
        print(f"Out-of-scope rejected end to end: {sum(rejected)}/{len(rejected)}")


if __name__ == "__main__":
    main()
