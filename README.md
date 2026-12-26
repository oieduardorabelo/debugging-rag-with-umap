# Debugging RAG with UMAP

A reader asks how a company spreads the cost of equipment over several years. The report calls it *depreciation*. Searching with three rewrites puts the right paragraph in second place. A second model sorts the results again and drops it to 16th.

**Why does that matter?** In retrieval-augmented generation (RAG), a language model uses passages from a search to answer a question. Our example app sends only the top five. At 16th, the paragraph never reaches the model.

We tested six search methods on one annual report. **Semantic search found evidence in the top five for all 30 baseline questions.** Other methods helped with some questions but scored lower overall. We measured retrieval only.

[Read the interactive article](https://oieduardorabelo.github.io/debugging-rag-with-umap/) · [Try the map](https://oieduardorabelo.github.io/debugging-rag-with-umap/#map) · [Open the notebook](rag_comparison.ipynb) · [See the scores](results/metrics.csv)

## See what changed

Uniform Manifold Approximation and Projection (UMAP) puts similar passages near each other on a map. Blue dots mark the top five results. Green rings mark the passages we need. Check the rankings too. Two passages can look close on the map and still answer different questions.

[View three saved plots](rag_comparison.ipynb#Explore-the-report-in-2D) or [download the interactive article](https://github.com/oieduardorabelo/debugging-rag-with-umap/raw/refs/heads/main/docs/article/interactive.html) and open it in your browser. Both work without Python.

- **q28 · Where did the answer go?** Switch from **Multi-query** to **Reranked**. Watch the blue dot disappear from the green ring.
- **q39 · Did we find both numbers?** Compare **Semantic** with **Raw + BM25**. Adding keyword search brings both figures into the top five.
- **q41 · Does the report give a price?** The top result gives a success rate. It never says how much each conversation cost.

## How to read the metrics

| Metric | How to read it | Better |
|---|---|---|
| [Hit count and hit rate at 5 (Hit@5)](results/metrics.csv) | Did the top five include at least one passage with the answer? Reranking got 27 hits in 30 questions, or 90%. | Higher |
| [Evidence rank](results/rankings.csv) | Where did the first passage with the answer appear? Rank 1 means it came first. | Lower |
| [Mean reciprocal rank at 20 (MRR@20)](results/metrics.csv) | Divide 1 by the first correct rank. Second place earns 0.5. A miss in the top 20 earns 0. Average across questions. | Higher |
| [Complete evidence](results/challenge_hits.csv) | Did the top five contain every fact needed? Semantic search found all the facts for 9 of 10 answerable challenges. | Higher |
| [Wins, ties and losses](results/metrics.csv) | Compared with semantic search, multi-query ranked the evidence higher once, the same 25 times and lower 4 times. | More wins, fewer losses |
| [Cosine distance](results/rankings.csv) | How similar do the question and passage look to the search model? A close match can still lack the answer. | Lower means more similar |
| [Median latency (50th percentile)](results/latency.csv) | Half of semantic searches took 8 milliseconds or less. | Lower |
| [90th percentile latency (P90)](results/latency.csv) | About 90% of semantic searches took 9.2 milliseconds or less. | Lower |
| [Index build time](results/build.csv) | Preparing the report for search took 9.5 seconds without labels and 95.4 seconds with generated labels. | Lower |

We timed 30 searches per method on one Mac after loading the models and warming them up. We reused saved drafts and rewrites and built each index once. [How we ran the experiment](docs/plan.md)

## Run locally

Install [uv](https://docs.astral.sh/uv/) and run these commands. The project uses Python 3.13.

```sh
git clone https://github.com/oieduardorabelo/debugging-rag-with-umap.git
cd debugging-rag-with-umap
uv sync --locked --python 3.13
uv run --python 3.13 --locked jupyter lab rag_comparison.ipynb
```

In Jupyter, select **Run All Cells**. The first run downloads three models and generates labels for 607 passages. This can take several minutes. Later runs reuse files in `.rag/`. No API key is needed.

To try different settings, change the values in the example cells and rerun them. For sliders, set `show_sliders = True` in the optional cell.

## Project files

- [Data](data/) includes the report, [30 baseline questions](data/questions.csv) and [12 challenges](data/challenges.csv).
- [Python code](rag_demo/) covers [search and scoring](rag_demo/retrieval.py), [saved plots](rag_demo/snapshots.py) and [interactive charts](rag_demo/charts.py).
- [Results](results/) include the rankings, scores and timings.

## Run the tests

```sh
uv run --python 3.13 --locked python -m unittest discover -s tests -v
```

To measure index build times again, run `uv run --python 3.13 --locked python -m rag_demo.benchmark`. This replaces [build.csv](results/build.csv) and leaves the notebook cache intact.
