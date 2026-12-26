"""Extra questions use reviewed source IDs from the first 30 questions."""

import pandas as pd

from .settings import DATA


def extend(questions, gold):
    extra = pd.read_csv(DATA / "challenges.csv", keep_default_na=False).set_index("id")
    groups = {}
    for q, row in extra.iterrows():
        # Each required fact may have more than one acceptable source.
        groups[q] = [set(gold[key]) for key in row.requires.split()]
        assert (row.type == "unanswered") == (not groups[q])
        gold[q] = sorted(set().union(*groups[q]))
    return pd.concat([questions, extra]), groups


def coverage(orders, groups, k=5):
    """Return per-question results. No answer key means no numeric score."""
    rows = {}
    for q, required in groups.items():
        if required:
            rows[q] = {}
            for method, order in orders[q].items():
                retrieved = set(order[:k])
                rows[q][method] = all(bool(retrieved & options) for options in required)
    return pd.DataFrame(rows)


def compare(complete, groups):
    single = [q for q, facts in groups.items() if len(facts) == 1]
    multiple = [q for q, facts in groups.items() if len(facts) > 1]
    return pd.DataFrame(
        {
            f"One fact / {len(single)}": complete[single].sum(axis=1),
            f"Both facts / {len(multiple)}": complete[multiple].sum(axis=1),
            f"Complete / {len(complete.columns)}": complete.sum(axis=1),
        }
    )


def missing_answers(orders, groups, docs, raw, original):
    rows = []
    for q, facts in groups.items():
        if facts:
            continue
        j = orders[q]["Semantic"][0]
        rows.append(
            dict(
                question=q,
                source=docs[j].id,
                distance=round(float(1 - raw[j] @ original[q]), 3),
                closest_passage=docs[j].page_content,
            )
        )
    return pd.DataFrame(rows)
