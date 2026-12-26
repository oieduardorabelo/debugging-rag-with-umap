"""Mean pooling for independent chunks and shared section windows."""

from functools import lru_cache

import numpy as np
import torch
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from .settings import CACHE, CE, DEVICE, ENC, REVS, digest


class Encoder(Embeddings):
    def __init__(self):
        self.tok = AutoTokenizer.from_pretrained(ENC, revision=REVS[ENC])
        model, info = AutoModel.from_pretrained(
            ENC,
            revision=REVS[ENC],
            output_loading_info=True,
            attn_implementation="eager",
        )
        assert not any(info.values()), info
        self.model = model.eval().to(DEVICE)

    @torch.inference_mode()
    def pool(self, groups, query=False):
        # Each group is a list of passages sharing one attention window.
        prefix = "search_query: " if query else "search_document: "
        texts = [prefix + "\n".join(g) for g in groups]
        batch = self.tok(
            texts, padding=True, return_offsets_mapping=True, return_tensors="pt"
        )
        offsets = batch.pop("offset_mapping").numpy()
        assert batch.input_ids.shape[1] <= 8192
        hidden = self.model(**batch.to(DEVICE)).last_hidden_state.cpu()
        vectors = []
        for group, positions, tokens in zip(groups, offsets, hidden):
            start = len(prefix)
            for passage in group:
                end = start + len(passage)
                # Ignore padding, instructions, special tokens and line breaks.
                mask = (
                    (positions[:, 1] > start)
                    & (positions[:, 0] < end)
                    & (positions[:, 1] > positions[:, 0])
                )
                assert mask.any()
                vectors.append(tokens[mask].mean(0))
                start = end + 1
        return torch.nn.functional.normalize(torch.stack(vectors), dim=1).numpy()

    def embed_documents(self, texts):
        return self.encode(texts).tolist()

    def embed_query(self, text):
        return self.encode([text], True)[0].tolist()

    def encode(self, texts, query=False):
        return np.vstack(
            [
                self.pool([[s] for s in texts[i : i + 12]], query)
                for i in range(0, len(texts), 12)
            ]
        )

    def late(self, docs):
        # Keep adjacent chunks together within each section. Reuse the last
        # two chunks as left context, keeping the larger window for overlaps.
        best = {}
        i = 0
        while i < len(docs):
            j = i
            size = 0
            while (
                j < len(docs)
                and docs[j].metadata["section"] == docs[i].metadata["section"]
            ):
                cost = docs[j].metadata["tokens"] + 2
                if size + cost > 1024:
                    break
                size += cost
                j += 1
            assert j > i
            vectors = self.pool([[d.page_content for d in docs[i:j]]])
            for k, v in enumerate(vectors, i):
                if k not in best or size > best[k][0]:
                    best[k] = (size, v)
            same = (
                j < len(docs)
                and docs[j].metadata["section"] == docs[i].metadata["section"]
            )
            i = max(i + 1, j - 2) if same else j
        return np.stack([best[k][1] for k in range(len(docs))])


def index(name, docs, texts, compute, *, return_collection=False, cache=CACHE):
    ids = [d.id for d in docs]
    key = digest(["mean-v1", REVS[ENC], ids, texts, [d.metadata for d in docs]])
    store = Chroma(
        collection_name=name + "-" + key[:16],
        persist_directory=str(cache / "chroma"),
        collection_metadata={"hnsw:space": "cosine"},
    )
    if not store.get(limit=1)["ids"] or len(store.get(include=[])["ids"]) != len(ids):
        vectors = compute()
        store._collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=vectors,
            metadatas=[d.metadata for d in docs],
        )
    data = store.get(include=["embeddings"])
    by_id = dict(zip(data["ids"], data["embeddings"]))
    assert set(by_id) == set(ids)
    matrix = np.array([by_id[k] for k in ids], dtype=np.float32)
    assert np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-5)
    return (matrix, store) if return_collection else matrix


@lru_cache(maxsize=1)
def load_reranker():
    tok = AutoTokenizer.from_pretrained(CE, revision=REVS[CE])
    model = (
        AutoModelForSequenceClassification.from_pretrained(CE, revision=REVS[CE])
        .eval()
        .to(DEVICE)
    )
    return tok, model


def rerank_scores(pairs):
    tok, model = load_reranker()
    values = []
    with torch.inference_mode():
        for i in range(0, len(pairs), 12):
            batch = tok(pairs[i : i + 12], padding=True, return_tensors="pt")
            assert batch.input_ids.shape[1] <= 512
            values.extend(model(**batch.to(DEVICE)).logits.flatten().tolist())
    return values
