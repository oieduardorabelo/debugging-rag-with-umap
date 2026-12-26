"""Small serial benchmark, with local models loaded and text already generated."""

from time import perf_counter

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

from .retrieval import fuse, top, words
from .vectors import rerank_scores


def measure(encoder, texts, labeled_texts, indexes, queries, questions):
    bm25 = BM25Okapi([words(t) for t in labeled_texts])
    raw = indexes["Raw"]

    def run(method, q):
        query, draft, *rewrites = queries[q]
        if method in ("Multi-query", "Reranked"):
            vectors = encoder.encode([query] + rewrites, query=True)
            lists = [top(raw @ v) for v in vectors]
            order = top(fuse(lists, len(raw)))
            if method == "Reranked":
                scores = rerank_scores([(query, texts[j]) for j in order])
                order = [order[i] for i in top(np.array(scores))]
            return order
        vector = encoder.encode([draft if method == "Draft" else query], query=True)[0]
        if method == "Context + BM25":
            lexical = bm25.get_scores(words(query))
            matches = [j for j in top(lexical) if lexical[j] > 0]
            return top(fuse([top(indexes["Context"] @ vector), matches], len(raw)))
        return top((indexes["Late"] if method == "Late" else raw) @ vector)

    prompts = {
        "Semantic": 0,
        "Draft": 1,
        "Multi-query": 1,
        "Reranked": 1,
        "Context + BM25": 0,
        "Late": 0,
    }
    rows = []
    for method, prompt_count in prompts.items():
        run(method, questions[0])
        times = []
        for q in questions:
            start = perf_counter()
            order = run(method, q)
            assert len(order) == 20
            times.append(1000 * (perf_counter() - start))
        rows.append(
            {
                "method": method,
                "median ms": np.median(times),
                "p90 ms": np.percentile(times, 90),
                "new query prompts": prompt_count,
                "pairs rescored": 20 if method == "Reranked" else 0,
            }
        )
    return pd.DataFrame(rows).set_index("method").round(2)
