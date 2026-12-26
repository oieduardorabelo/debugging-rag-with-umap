---
title: "Debugging RAG with UMAP: Why the Right Passage Fell from 2nd to 16th"
published: false
description: "Follow one passage through six RAG techniques and build a UMAP view in Python to see where useful evidence drops out."
tags: rag, python, machinelearning, ai
---

We asked a simple question about Microsoft’s 2026 annual report.

> How is the cost of physical assets spread across accounting periods?

The report says it uses the **straight-line method** to depreciate equipment. Our reader never used the word *depreciation*. Even so, search found the right paragraph. After three rewrites, it ranked second.

Then we added a model trained to pick the most relevant passages. The paragraph fell to **16th**.

In retrieval-augmented generation (RAG), an app finds passages and gives them to a language model to help it answer. Our example app sends only five. Somewhere between finding the evidence and handing it to the model, we lost it.

How would you find the step that went wrong?

## What you’ll learn

We’ll follow one paragraph through six ways to search. We’ll use UMAP to see which passages reach the model and check the rankings to see what changed. The ranks below apply to the opening question alone. Each method starts from semantic search, except reranking, which starts from the multi-query results.

| Technique | What it aims to do | Rank for this question |
|---|---|---:|
| 1. Semantic search | Match the meaning across different wording | 4th |
| 2. Query expansion with a draft answer | Add terms the reader may have left out | 6th |
| 3. Multi-query search | Try several ways to describe the same idea | 2nd |
| 4. Cross-encoder reranking | Move the best answer in a shortlist to the top | 16th |
| 5. Context labels and BM25 | Add missing context and match exact terms | 17th |
| 6. Late chunking | Use nearby sentences to clarify meaning | 3rd |

Then we’ll compare results across 30 questions, test a question that needs two passages and build a debugging view in Python.

## How we split the report into 607 chunks

A **chunk** is one passage the search engine can return. We started with one paragraph per chunk. After skipping tables, headings and paragraphs with fewer than five words, we had 605 paragraphs.

We used LangChain’s `RecursiveCharacterTextSplitter` to split long paragraphs. We set a limit of **256 tokens** per chunk, counted with the ModernBERT tokenizer. A token can be a word or part of one. We used **zero overlap**, so consecutive chunks never repeat text from the split.

Only two paragraphs needed splitting. Each became two chunks, giving us **603 + 4 = 607 chunks**. All six methods used the same boundaries. Even late chunking kept the same passages while letting the model read nearby text.

## 1. Semantic search

When readers lack the technical term, semantic search can still find the concept. It put the depreciation paragraph **fourth**, inside our five-passage limit.

A good first test is to search with the reader’s exact words. That gives us a baseline for every change that follows.

![The question goes to search, which ranks 607 passages and sends the top five to the reader.](https://raw.githubusercontent.com/oieduardorabelo/debugging-rag-with-umap/main/docs/article/png/search.png)

We used ModernBERT to turn each passage into a list of numbers called an *embedding*. We did the same for the question.

Semantic search compares the question’s embedding with every passage embedding and ranks them by similarity. For our question, the first result discusses how long a company has to value assets after an acquisition. It mentions assets and time periods. You can see the connection, but it answers a different question.

What else did search pick?

## Debugging with UMAP

UMAP stands for *Uniform Manifold Approximation and Projection*. It turns each embedding into a point on a two-dimensional map, trying to keep similar passages near each other.

We fit UMAP once on the 607 original passages. We then projected the question onto that same map. Each search method gets to highlight its five picks. Keeping the map fixed lets us compare them.

[Try the interactive map](https://oieduardorabelo.github.io/debugging-rag-with-umap/#map). Choose **q28**, then switch from **Multi-query** to **Reranked**.

The blue dots show the top five. The green ring marks the evidence. The orange marker shows the question.

![UMAP of the original report. Four blue results cluster near the orange question. A fifth sits farther left. The green ring marks the depreciation passage.](https://raw.githubusercontent.com/oieduardorabelo/debugging-rag-with-umap/main/docs/article/png/map.png)

Four results sit near the question. Three discuss asset valuation or amortization of intangible assets. Only one explains how to spread the cost of physical equipment over time. The fifth result, farther left, discusses how assets are allocated to business segments.

That gives us a useful lead. The search found several accounting passages that sound plausible. Reading them reveals the distinction we need to test next. Can we get the passage about **physical assets** ahead of the ones about **intangible assets**?

There’s a catch. The map squeezes a lot of information into two dimensions. The closest point to the question on this map is result 3. The search engine ranked two passages ahead of it. Use the map to spot something worth investigating. Check the original distances, ranks and passage text before drawing a conclusion.

## 2. Query expansion with a draft answer

A draft answer can supply words the report uses. Adding one to our question pushed the paragraph from **fourth to sixth**, just outside the cutoff.

Qwen generated this sentence for our question.

> Physical asset costs are allocated over time to match their usage and economic benefit in financial statements.

It sounds plausible. It also leaves out both *depreciation* and *straight-line*. The generated sentence describes a general accounting principle. With just five slots, the model now gets no direct evidence for the method Microsoft uses.

A single draft gives us one guess at the vocabulary. Let’s try several.

## 3. Multi-query search

Rewriting a question several ways gives search more chances to match the report’s vocabulary. Our paragraph rose from **fourth to second**.

We kept the original question and added three rewrites. One was especially direct.

> Physical asset depreciation calculation method

We searched four times and merged the lists. Each appearance in the first 20 earned a passage points, with more points for higher positions. This technique is called *reciprocal rank fusion*.

Here are three of the passages in both searches. The other two held their positions.

| Passage topic | Original | With rewrites |
|---|---:|---:|
| Time allowed to value acquired assets | 1 | 4 |
| Amortization expenses | 2 | 1 |
| **Depreciation of equipment** | **4** | **2** |

On a map that highlights the top five, both searches would light up the same dots.

That’s the first debugging lesson. **The map shows which passages made the cut. The ranking shows their order.** If the app could send only two passages, this invisible change would decide whether the model saw the answer.

## 4. Cross-encoder reranking

When several passages sound relevant, a reranker can check which one best answers the question. Here it moved the right passage from **second to 16th**.

The first search scored the question and each passage using embeddings computed separately. A reranker can read the question and a candidate together. We gave this model, called a *cross-encoder*, the same 20 passages from multi-query search.

Look at the same area of the UMAP plot before and after reranking. The numbers are ranks and Q marks the question. The green ring marks the depreciation paragraph. Each view leaves out one top-five result outside this area.

![UMAP close-up. The evidence at rank two in the upper plot falls outside the top five in the lower plot.](https://raw.githubusercontent.com/oieduardorabelo/debugging-rag-with-umap/main/docs/article/png/compare.png)

Before reranking, the ring contains a 2. Afterward, it contains only a gray dot. The passage about amortization expenses still holds first place. To find out how far the evidence fell, we checked all 20 positions.

![The evidence ranked fourth with semantic search, second with rewrites and sixteenth after reranking.](https://raw.githubusercontent.com/oieduardorabelo/debugging-rag-with-umap/main/docs/article/png/rank.png)

Semantic and multi-query search still gave the answer model enough evidence. Reranking removed it from the five passages the model would read.

This narrows the investigation. The right passage was already in the shortlist. I’d start by comparing the reranker’s scores for the passages about physical and intangible assets.

## 5. Context labels and BM25

A label can explain what a passage is about. BM25 can reward exact word matches. Together they put the paragraph **17th**, down from fourth with semantic search.

We generated a short label for each passage using its heading and nearby text. We also tried BM25, a keyword search method that rewards matching terms. We tested each change separately before combining them.

| What we searched | Rank of the depreciation paragraph |
|---|---:|
| Original text with semantic search | 4 |
| Add keyword search | 9 |
| Add labels alone | 9 |
| Add both | 17 |

This is where a fixed map can mislead you. It shows the original passage embeddings. The new search also uses generated labels and keyword scores. If a result looks far away, inspect the label and matching words before deciding it’s irrelevant.

## 6. Late chunking

Reading nearby sentences can help the encoder understand a passage that depends on earlier text. Our paragraph ranked **third**, one place higher than with semantic search.

Imagine reading a sentence that starts with “These assets.” You’d probably look back a few lines to find out which assets the author meant.

With *late chunking*, the encoder reads neighboring passages together. We then average the token embeddings inside each passage to create its search vector. The passage boundaries stay the same, but the words have already been read in context.

A useful distinction here is **when** context enters the search. Labels add text before encoding. Late chunking lets the encoder read the surrounding text before we split its output into passage vectors.

## Would you choose the winner from one question?

If we stopped here, multi-query would look like the best choice. We ran the same comparison on all 30 baseline questions.

**Hit@5** counts questions where an accepted passage appeared in the first five. **MRR@20** rewards finding it early. First place earns 1, second earns ½, and a miss in the first 20 earns zero. We average those scores across questions.

| Search method | Hits in top five | MRR@20 |
|---|---:|---:|
| Semantic | 30/30 | 0.958 |
| Draft | 29/30 | 0.956 |
| Multi-query | 30/30 | 0.890 |
| Reranked | 27/30 | 0.875 |
| Context + BM25 | 26/30 | 0.764 |
| Late chunking | 30/30 | 0.890 |

Multi-query improved the rank for our opening question, tied on 25 and lost ground on four. Semantic search had the best average rank score. It also took a median of 8 ms per warm search, compared with 47 ms for the reranked pipeline. These timings come from one Mac with generated text cached. Generating fresh rewrites would add time.

With 30 hits out of 30, we’d reached the limit of what Hit@5 could tell us. So we changed the question.

## What if the answer needs two passages?

> How many more shares were reserved for the employee purchase plan than bought back during FY26?

This question needs two pieces of evidence. We marked both on the map and checked their positions in semantic search. The buyback figure ranked third. The number of shares reserved ranked sixth.

![Semantic search found 36 million shares bought back at rank three. The 57 million shares reserved came sixth, outside the top five.](https://raw.githubusercontent.com/oieduardorabelo/debugging-rag-with-umap/main/docs/article/png/cutoff.png)

The answer is **21 million shares**. You need both 57 million and 36 million to calculate it. Counting a single hit would hide the missing number.

Allowing six passages would give the model both figures. With a hard limit of five, we could instead combine semantic search and BM25 on the original text. That put the two figures in positions three and five.

Across ten answerable challenges, semantic search found every required fact for nine. Adding BM25 to the original text got all ten, as did labels alone. Combining them got seven.

Two more challenges had no reported answer. For example, the top result for a question about Air India’s cost per conversation gives a 97% success rate and a conversation count. Neither tells us the price. Even a passage about exactly the right topic can leave the reader empty-handed.

## How to build the same debugging view

If you already have embeddings, you can add a map without changing your search pipeline. Here’s a small example using Python, `umap-learn` and Matplotlib. Each row in `vectors` represents one passage. Use the same embedding model for the question. The result lists and the evidence list contain zero-based row numbers.

```python
import matplotlib.pyplot as plt
import numpy as np
import umap

def compare(vectors, question_vector, evidence, before, after):
    model = umap.UMAP(metric="cosine", random_state=42)
    xy = model.fit_transform(vectors)
    q = model.transform(np.asarray(question_vector).reshape(1, -1))[0]

    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(10, 5))
    for ax, title, rows in zip(axes, ["Before", "After"], [before, after]):
        ax.scatter(*xy.T, s=8, color="lightgray")
        ax.scatter(*q, marker="*", color="darkorange", s=120)
        ax.scatter(*xy[list(evidence)].T, s=200, facecolors="none",
                   edgecolors="seagreen", linewidths=2)
        for rank, row in enumerate(rows[:5], 1):
            ax.text(*xy[row], str(rank), color="navy", ha="center", va="center")
        ax.set_title(title)
        ax.set_axis_off()
    plt.show()
```

The key line is `fit_transform(vectors)`. Run it once, outside the loop. If you build a fresh map for each method, points can move even when the search results stay the same.

For our experiment we used `nomic-ai/modernbert-embed-base` for embeddings, `Qwen/Qwen2.5-1.5B-Instruct` for generated text and `cross-encoder/ms-marco-MiniLM-L6-v2` for reranking. We compared every passage with the query using cosine similarity, so approximate search couldn’t introduce extra differences.

## How I’d debug the next failure

I’d start with semantic search for this report. Then I’d take a question the app got wrong and work through three checks.

1. **Find the evidence on the map.** Mark the passages a reader would need. Switch methods and see which ones enter or leave the top five.
2. **Check the rank before and after each change.** Sixth place suggests trying a larger reading budget. A fall from second to 16th points straight to the reranker.
3. **Read the selected text.** Can you answer the question using only those passages? For a comparison, underline both numbers. For a price, look for the currency and unit.

This experiment covers one report. The challenge questions reuse baseline facts, and our labels may miss other valid passages. We measured retrieval only. Whether a model writes a correct answer or knows when to say “I don’t know” needs a separate test.

The next time an answer looks wrong, pick one passage that would have helped. Where did it disappear? For our depreciation question, that one check told us which model to investigate. For the shares question, it showed we were one passage short.

[Explore the notebook, source code and full rankings on GitHub](https://github.com/oieduardorabelo/debugging-rag-with-umap).
