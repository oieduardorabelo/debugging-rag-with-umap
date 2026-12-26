"""Shared search and evaluation steps. A chunk's row number stays fixed."""

import re

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

from .settings import RESULTS
from .vectors import rerank_scores


class Rankings(dict):
    """Keep the original method scores next to the ranked chunk IDs."""

    def __init__(self):
        super().__init__()
        self.scores = {}

    def add(self, question_id, scores):
        self.scores[question_id] = scores
        self[question_id] = top(scores)


def top(scores):
    """Highest score first. Keep the original order for ties."""
    return np.argsort(-scores, kind="stable")[:20].tolist()


def search(matrix, questions):
    rankings = Rankings()
    for question_id, vector in questions.items():
        similarities = matrix @ vector
        rankings.add(question_id, similarities)
    return rankings


def fuse(lists, chunk_count):
    """A chunk can earn one vote per list. Earlier results get more weight."""
    votes = np.zeros(chunk_count)
    for ranking in lists:
        for rank, chunk in enumerate(ranking, start=1):
            votes[chunk] += 1 / (60 + rank)
    return votes


def combine_queries(raw, query_vectors, baseline):
    rankings = Rankings()
    for q, vectors in query_vectors.items():
        lists = [baseline[q]]
        # Slots 0 and 1 are the original question and the draft.
        for rewrite in vectors[2:]:
            lists.append(top(raw @ rewrite))
        rankings.add(q, fuse(lists, len(raw)))
    return rankings


def rerank(questions, texts, candidates):
    pairs = []
    for q, ranking in candidates.items():
        for chunk in ranking:
            pairs.append((questions.at[q, "question"], texts[chunk]))
    scores = iter(rerank_scores(pairs))
    result = Rankings()
    for q, ranking in candidates.items():
        by_chunk = {chunk: next(scores) for chunk in ranking}
        result.scores[q] = by_chunk
        result[q] = sorted(ranking, key=lambda j: (-by_chunk[j], j))
        assert set(result[q]) == set(ranking)
    return result


def words(text):
    return re.findall(r"\w+", text.lower())


def add_keywords(texts, questions, dense):
    bm25 = BM25Okapi([words(text) for text in texts])
    rankings = Rankings()
    for q, question in questions.question.items():
        scores = bm25.get_scores(words(question))
        matches = [j for j in top(scores) if scores[j] > 0]
        rankings.add(q, fuse([dense[q], matches], len(texts)))
    return rankings


def show_results(order, docs, distances, evidence):
    rows = []
    for rank, j in enumerate(order[:5], start=1):
        rows.append(
            dict(
                rank=rank,
                chunk=docs[j].id,
                distance=round(float(distances[j]), 3),
                evidence="Yes" if j in evidence else "",
                passage=docs[j].page_content[:95],
            )
        )
    return pd.DataFrame(rows).set_index("rank")


def first_rank(order, evidence):
    for rank, j in enumerate(order, 1):
        if j in evidence:
            return rank
    return 21  # Display as a miss and give zero credit.


def evaluate(methods, questions, gold):
    orders = {}
    ranks = {}
    for q in questions.index:
        orders[q] = {}
        ranks[q] = {}
        for method, rankings in methods.items():
            order = rankings[q]
            assert len(order) == len(set(order)) == 20
            orders[q][method] = order
            ranks[q][method] = first_rank(order, gold[q])
    return orders, pd.DataFrame(ranks)


def summarize(ranks, reference="Semantic"):
    hit = ranks <= 5
    credit = (1 / ranks).where(ranks <= 20, 0)
    change = ranks - ranks.loc[reference]
    return pd.DataFrame(
        {
            "Hits": hit.sum(axis=1),
            "Hit@5": hit.mean(axis=1),
            "MRR@20": credit.mean(axis=1),
            "Wins": (change < 0).sum(axis=1),
            "Ties": (change == 0).sum(axis=1),
            "Losses": (change > 0).sum(axis=1),
        }
    ).round(3)


def export(methods, docs, raw, questions, gold, queries, ranks):
    rows = []
    for q in questions:
        distances = 1 - raw @ questions[q]
        for method, rankings in methods.items():
            ranking = rankings[q]
            for rank, j in enumerate(ranking, 1):
                rows.append(
                    [
                        q,
                        method,
                        rank,
                        docs[j].id,
                        distances[j],
                        rankings.scores[q][j],
                        j in gold[q],
                    ]
                )
    results = pd.DataFrame(
        rows,
        columns=[
            "question",
            "method",
            "rank",
            "chunk",
            "distance",
            "score",
            "evidence",
        ],
    )
    results.to_csv(RESULTS / "rankings.csv", index=False)
    pd.DataFrame.from_dict(
        queries, orient="index", columns=["original", "draft", "A", "B", "C"]
    ).to_csv(RESULTS / "queries.csv")
    summarize(ranks).to_csv(RESULTS / "metrics.csv")
    print(len(results), "ranked results saved in", RESULTS.name)
