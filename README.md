# Debugging RAG with UMAP

A reader asks how a company spreads equipment costs across years. The report calls it depreciation. Multi-query search finds the right paragraph in second place. Reranking drops it to 16th.

Follow that paragraph through six retrieval techniques. Use UMAP to see which passages reach the model, then check the full rankings to find where the evidence disappeared.

[Read the illustrated article](docs/article/) · [Explore the notebook](rag_comparison.ipynb) · [How to read the metrics](#how-to-read-the-metrics) · [See the scores](results/metrics.csv)

To try the interactive map without running Python, [download the self-contained article](https://github.com/oieduardorabelo/debugging-rag-with-umap/raw/refs/heads/main/docs/article/interactive.html) and open it in your browser. Start with **q28** and switch between **Multi-query** and **Reranked**.

For a quick visual walkthrough, jump to [Explore the report in 2D](rag_comparison.ipynb#Explore-the-report-in-2D). Three saved plots show what changed for q28 and q39 without running the notebook.

## A short reading path

1. See how three sentences turn into points on a map.
2. Follow **q28**. Rewriting moved the answer from fourth to second. Reranking pushed it down to 16th.
3. Compare **q39**. A correct answer needs two facts. Try changing how many passages the app can read.
4. Read **q41**. A passage can be close to the question and still leave it unanswered.

The notebook includes saved outputs. The three experiments show plain tables or text by default. Change their function arguments and rerun the cells to try other values. For live sliders in a widget-compatible Jupyter session, set `show_sliders = True` in the optional cell. Before sharing, switch it back to `False` and clear that cell’s output. The two standalone Plotly charts are generated as `results/umap.html` and `results/explore.html`.

## How to read the metrics

Start with **hit rate at 5 (Hit@5)** to see whether the model received any useful evidence. Use **mean reciprocal rank at 20 (MRR@20)** to tell apart methods with the same hit rate. For questions that need several facts, check **complete evidence**.

| Metric | What it measures | How to read it | Better |
|---|---|---|---|
| [Cosine distance](results/rankings.csv) | How closely the question and passage embeddings align | Zero means the vectors point in the same direction. A close match can still miss the answer. | Lower means more similar |
| [Evidence rank](results/rankings.csv) | Position of the first accepted passage | For q28, reranking moved the passage from 2nd to 16th, outside the top five. | Lower |
| [Hit count and hit rate at 5 (Hits and Hit@5)](results/metrics.csv) | Count and share of questions with at least one accepted passage in the top five | Reranking scored 27 hits out of 30, or 90%. | Higher |
| [Mean reciprocal rank at 20 (MRR@20)](results/metrics.csv) | Mean reciprocal rank of the first accepted passage | Rank 1 earns 1, rank 2 earns 0.5, and a miss in the top 20 earns 0. Average across questions. | Higher |
| [Complete evidence](results/challenge_hits.csv) | Questions with every required fact in the top five | Semantic search found all facts for 9 of 10 answerable challenges. For q39, the second fact ranked sixth. | Higher |
| [Wins / ties / losses](results/metrics.csv) | Changes in evidence rank compared with semantic search | Multi-query improved 1 question, tied on 25 and lost ground on 4. | More wins, fewer losses |
| [Median latency (50th percentile)](results/latency.csv) | Typical search time | Half of semantic searches took 8 milliseconds or less. | Lower |
| [90th percentile latency (P90)](results/latency.csv) | Search time at the 90th percentile | About 90% of semantic searches finished within 9.2 milliseconds. | Lower |
| [Index build time](results/build.csv) | Time to prepare and store the passages and read back their vectors | The original index took 9.5 seconds. With generated labels it took 95.4 seconds. | Lower |

Search times cover 30 requests per method after warm-up on one Mac. They exclude model loading and use cached drafts and rewrites. Each index was built once. See the [experiment design](docs/plan.md) for details.

**Uniform Manifold Approximation and Projection (UMAP)** turns passage embeddings into a two-dimensional map. Use it to spot which passages enter or leave the top five. Check their ranks and read the text to confirm what changed. Distance on the map can be misleading.

## Run locally

Install [uv](https://docs.astral.sh/uv/) and run these commands. The project uses Python 3.13.

```sh
git clone https://github.com/oieduardorabelo/debugging-rag-with-umap.git
cd debugging-rag-with-umap
uv sync --locked --python 3.13
uv run --python 3.13 --locked jupyter lab rag_comparison.ipynb
```

Use the project kernel and select **Run All Cells**. The first run downloads three models and generates 607 passage labels. This can take several minutes on Apple Silicon and longer on CPU. No API key or Ollama server is needed. The notebook caches generated text and Chroma indexes in `.rag/`.

## Find your way around

| Location | What to look for |
| --- | --- |
| [data](data/) | Original Word report, [30 baseline questions](data/questions.csv) and [12 challenges](data/challenges.csv) |
| [docs/plan.md](docs/plan.md) | Experiment design, assumptions and limits |
| [rag_demo](rag_demo/) | Python helpers grouped by task |
| [results](results/) | [Baseline metrics](results/metrics.csv), [challenge results](results/challenge_hits.csv), [query timings](results/latency.csv), [index costs](results/build.csv) and full rankings |
| [tests](tests/) | Small examples that check ranking and scoring without downloading models |

## Read the code in this order

1. [report.py](rag_demo/report.py) reads and splits the source. [generation.py](rag_demo/generation.py) creates search hints.
2. [vectors.py](rag_demo/vectors.py) turns text into numbers. [retrieval.py](rag_demo/retrieval.py) searches and scores results.
3. [challenges.py](rag_demo/challenges.py) checks that each required fact was found. [charts.py](rag_demo/charts.py) draws the plots.
4. [latency.py](rag_demo/latency.py) times warm searches. [benchmark.py](rag_demo/benchmark.py) measures fresh indexes. [settings.py](rag_demo/settings.py) lists paths and model versions.

## Check your changes

```sh
uv run --python 3.13 --locked python -m unittest discover -s tests -v
```

To replace the recorded index costs, run `uv run --python 3.13 --locked python -m rag_demo.benchmark`. This rebuilds the three indexes in temporary directories, including all 607 labels. It leaves your notebook caches in place.
