"""Generate local search hints with Qwen and cache each prompt."""

import torch
from transformers import AutoTokenizer

from .settings import CACHE, DEVICE, GEN, REVS, digest


def context_prompts(docs):
    for i, d in enumerate(docs):
        neighbors = " ".join(
            x.page_content
            for x in docs[max(0, i - 1) : i + 2]
            if x != d and x.metadata["section"] == d.metadata["section"]
        )
        yield (
            f"Microsoft annual report 2026. Section: {d.metadata['section']}. "
            f"Nearby text: {neighbors[:400]}\nPassage: {d.page_content}\n"
            "Write only a short factual topic label for the passage, naming the entity "
            "and topic in under 12 words. Use no unsupported details."
        )


def generate(prompts, limit, batch=8, *, cache=CACHE):
    from langchain_huggingface import HuggingFacePipeline
    from transformers import pipeline

    folder = cache / "generation"
    folder.mkdir(exist_ok=True)
    files = [
        folder / (digest([GEN, REVS[GEN], p, limit, "greedy"]) + ".txt")
        for p in prompts
    ]
    pending = sorted(
        (i for i, f in enumerate(files) if not f.exists()),
        key=lambda i: len(prompts[i]),
    )
    if pending:
        tok = AutoTokenizer.from_pretrained(
            GEN, revision=REVS[GEN], padding_side="left"
        )
        pipe = pipeline(
            "text-generation",
            model=GEN,
            revision=REVS[GEN],
            tokenizer=tok,
            device=DEVICE,
            dtype=torch.float16 if DEVICE == "mps" else torch.float32,
        )
        llm = HuggingFacePipeline(pipeline=pipe, batch_size=batch)
        for j in range(0, len(pending), batch):
            ix = pending[j : j + batch]
            chats = [
                tok.apply_chat_template(
                    [dict(role="user", content=prompts[i])],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for i in ix
            ]
            out = llm.batch(
                chats,
                pipeline_kwargs=dict(
                    max_new_tokens=limit,
                    do_sample=False,
                    return_full_text=False,
                    batch_size=batch,
                    pad_token_id=tok.pad_token_id,
                ),
            )
            for i, s in zip(ix, out):
                assert s.strip()
                files[i].write_text(s.strip())
            if j % 80 == 0:
                print(j + len(ix), "of", len(pending), flush=True)
    return [f.read_text() for f in files]


def expansions(questions):
    import re

    prompts = []
    for q in questions.question:
        prompts.extend(
            [
                f"Give a plausible one-sentence answer for search only. No explanation. Question: {q}",
                f"Rewrite this question as three distinct short search queries. Return three lines, one per query, without answers or commentary. Question: {q}",
            ]
        )
    outputs = generate(prompts, 96)
    result = {}
    for i, (qid, r) in enumerate(questions.iterrows()):

        def parse(s):
            lines = [re.sub(r"^[\d.*) -]+", "", x).strip('" ') for x in s.splitlines()]
            return list(
                dict.fromkeys(
                    x for x in lines if x and x != r.question and not x.endswith(":")
                )
            )

        variants = parse(outputs[2 * i + 1])
        if len(variants) != 3:
            variants = parse(
                generate([prompts[2 * i + 1] + " Number each query 1 to 3."], 96)[0]
            )
        if len(variants) != 3:
            raise ValueError((qid, variants))
        result[qid] = [r.question, r.question + " " + outputs[2 * i], *variants]
    return result
