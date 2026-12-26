"""Source offsets and local model setup for the retrieval notebook."""

import hashlib
import json

import pandas as pd
from docx import Document as Word
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers import AutoTokenizer

from .settings import CACHE, DATA, ENC, REVS


def corpus():
    path = DATA / "2026_AnnualReport.docx"
    paragraphs = [
        " ".join("".join(t.text or "" for t in p._p.xpath(".//w:t")).split())
        for p in Word(path).paragraphs
    ]
    tok = AutoTokenizer.from_pretrained(ENC, revision=REVS[ENC])
    split = RecursiveCharacterTextSplitter(
        chunk_size=256,
        chunk_overlap=0,
        length_function=lambda s: len(tok.encode(s, add_special_tokens=False)),
        add_start_index=True,
    )
    docs = []
    section = "Front matter"
    for i, text in enumerate(paragraphs):
        if not text:
            continue
        if i in (3, 30, 34, 57, 64) or (
            text.isupper() and len(text) < 120 and i not in (236, 934)
        ):
            section = text
            continue
        if len(text.split()) < 5:
            continue
        for c in split.create_documents([text]):
            start = c.metadata["start_index"]
            end = start + len(c.page_content)
            assert start >= 0 and text[start:end] == c.page_content
            docs.append(
                Document(
                    id=f"p{i:04}-{start:04}",
                    page_content=c.page_content,
                    metadata=dict(
                        section=section,
                        paragraph=i,
                        start=start,
                        end=end,
                        tokens=len(
                            tok.encode(c.page_content, add_special_tokens=False)
                        ),
                    ),
                )
            )
    questions = pd.read_csv(DATA / "questions.csv").set_index("id")
    gold = {}
    for q, r in questions.iterrows():
        assert paragraphs[r.paragraph_id][r.start : r.end] == r.answer_span, q
        gold[q] = [
            j
            for j, d in enumerate(docs)
            if d.metadata["paragraph"] == r.paragraph_id
            and d.metadata["start"] <= r.start
            and d.metadata["end"] >= r.end
        ]
        assert gold[q], q
    # The same FY26 revenue appears in the letter and the results section.
    for j, doc in enumerate(docs):
        if (
            doc.metadata["paragraph"] in (11, 299)
            and questions.at["q04", "answer_span"] in doc.page_content
        ):
            gold["q04"].append(j)
    manifest = dict(
        source=hashlib.sha256(path.read_bytes()).hexdigest(),
        tokens=256,
        overlap=0,
        chunks=[dict(id=d.id, text=d.page_content, **d.metadata) for d in docs],
    )
    (CACHE / "chunks.json").write_text(json.dumps(manifest, indent=2))
    return docs, questions, gold
