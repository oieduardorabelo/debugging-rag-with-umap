"""Optional benchmark. Run in a separate process to leave notebook caches intact."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import pandas as pd

from . import generation, report, vectors
from .settings import RESULTS


def size_mib(folder):
    return sum(p.stat().st_size for p in folder.rglob("*") if p.is_file()) / 2**20


def build_indexes(folder, docs, encoder):
    """Measure a new Chroma directory per index, including writes and readback."""
    texts = [doc.page_content for doc in docs]
    records = []
    for name in ["raw", "late", "context"]:
        directory = folder / name
        directory.mkdir()
        start = perf_counter()
        passages = texts
        if name == "context":
            labels = generation.generate(
                list(generation.context_prompts(docs)), 24, cache=directory
            )
            passages = [label + "\n" + text for label, text in zip(labels, texts)]
        label_time = perf_counter() - start if name == "context" else 0

        def compute(name=name, passages=passages):
            if name == "late":
                return encoder.late(docs)
            return encoder.encode(passages)

        matrix = vectors.index(name, docs, passages, compute, cache=directory)
        elapsed = perf_counter() - start
        records.append(
            {
                "index": name,
                "chunks": len(docs),
                "label_seconds": label_time,
                "total_seconds": elapsed,
                "vector_MiB": matrix.nbytes / 2**20,
                "Chroma_MiB": size_mib(directory / "chroma"),
                "label_prompts": len(docs) if name == "context" else 0,
            }
        )
        print(records[-1], flush=True)
    pd.DataFrame(records).to_csv(folder.parent / "build.csv", index=False)


def main():
    output = RESULTS
    docs, _, _ = report.corpus()
    encoder = vectors.Encoder()
    encoder.encode(["Warm up the encoder."])
    with TemporaryDirectory(dir=output) as tmp:
        build_indexes(Path(tmp).resolve(), docs, encoder)


if __name__ == "__main__":
    main()
