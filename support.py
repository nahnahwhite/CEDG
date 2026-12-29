"""Source-blind local spans and strictly gated support aggregation."""

import math
import re

import torch

ABBREVIATIONS = {
    "mr.",
    "mrs.",
    "ms.",
    "dr.",
    "prof.",
    "sr.",
    "jr.",
    "st.",
    "vs.",
    "etc.",
    "fig.",
    "no.",
    "inc.",
    "ltd.",
}


def sentence_spans(text):
    result = []
    start = 0

    def add(a, b):
        while a < b and text[a].isspace():
            a += 1
        while b > a and text[b - 1].isspace():
            b -= 1
        if a < b:
            result.append((a, b))

    for m in re.finditer(r"""[.!?。！？]["”’')\]]*(?:\s+|$)|\n+""", text):
        prefix = text[: m.end()].rstrip()
        if "\n" not in m.group():
            word = prefix.split()[-1] if prefix.split() else ""
            if word.lower() in ABBREVIATIONS or re.search(
                r"(?:\b[A-Za-z]\.){2,}$", word
            ):
                continue
        add(start, m.end())
        start = m.end()
    add(start, len(text))
    return result


def split_tokens(text, start, end, tok, limit, overlap):
    part = text[start:end]
    offsets = tok(part, add_special_tokens=False, return_offsets_mapping=True)[
        "offset_mapping"
    ]
    offsets = [(a, b) for a, b in offsets if b > a]
    if not offsets:
        return []
    if len(offsets) <= limit:
        return [(start, end)]
    out = []
    for j in range(0, len(offsets), limit - overlap):
        group = offsets[j : j + limit]
        out.append((start + group[0][0], start + group[-1][1]))
        if j + limit >= len(offsets):
            break
    return out


def spans_for_document(text, tok):
    """Only document text; no question answer, support identity or source quote."""
    sentences = sentence_spans(text)
    result = []
    seen = set()
    for kind, intervals, limit, overlap in (
        ("sentence", sentences, 192, 48),
        (
            "adjacent_sentences",
            [(sentences[i][0], sentences[i + 1][1]) for i in range(len(sentences) - 1)],
            320,
            64,
        ),
    ):
        for a, b in intervals:
            for start, end in split_tokens(text, a, b, tok, limit, overlap):
                if (start, end) in seen:
                    continue
                seen.add((start, end))
                result.append(
                    {"kind": kind, "start": start, "end": end, "text": text[start:end]}
                )
    return result


def toks(x):
    return set(re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", str(x).casefold()))


def similarity(a, b):
    x, y = toks(a), toks(b)
    return 2 * len(x & y) / (len(x) + len(y)) if x and y else 0.0


def select_spans(spans, claim, top_each=4):
    result = []
    for kind in ("sentence", "adjacent_sentences"):
        candidates = [s for s in spans if s["kind"] == kind]
        ranked = sorted(
            candidates,
            key=lambda s: (-similarity(s["text"], claim), s["start"], s["end"]),
        )
        result.extend(ranked[:top_each])
    return result


def prob(p):
    v = {k: float(p[k]) for k in ("entailment", "contradiction", "neutral")}
    if (
        not all(math.isfinite(x) and 0 <= x <= 1 for x in v.values())
        or abs(sum(v.values()) - 1) > 1e-3
    ):
        raise ValueError("Invalid NLI probabilities")
    return v


def strength(p):
    p = prob(p)
    e, c, n = (p[k] for k in ("entailment", "contradiction", "neutral"))
    return (
        max(0.0, e - max(c, n))
        if e >= 0.65 and e - max(c, n) >= 0.2 and c <= 0.2
        else 0.0
    )


def windows(text, tok, threshold=384, span=256, overlap=64):
    ids = tok(text, add_special_tokens=False)["input_ids"]
    if len(ids) <= threshold:
        return [text]
    step = max(1, span - overlap)
    out = []
    for start in range(0, len(ids), step):
        chunk = ids[start : start + span]
        if not chunk:
            break
        out.append(tok.decode(chunk, skip_special_tokens=True))
        if start + span >= len(ids):
            break
    return out


def matrix(model, tokenizer, docs, claims, batch_size):
    """Rows index candidate documents. Columns follow the graph's sorted fact IDs."""
    names = ("entailment", "contradiction", "neutral")
    labels = {str(v).lower(): int(k) for k, v in model.config.id2label.items()}
    if set(labels) != set(names) or len(set(labels.values())) != 3:
        raise ValueError("Expected an NLI checkpoint with explicit three-way id2label")
    if not tokenizer.is_fast:
        raise ValueError("A fast NLI tokenizer with character offsets is required")
    scores = [[0.0 for _ in claims] for _ in docs]
    whole, local = [], []
    for i, doc in enumerate(docs):
        body = doc["text"]
        prefix = f"Title: {doc['title']}. " if doc.get("title") else ""
        parts = windows(body, tokenizer)
        spans = spans_for_document(body, tokenizer)
        for j, claim in enumerate(claims):
            ranked = sorted(((similarity(p, claim), p) for p in parts), reverse=True)
            whole.extend((i, j, prefix + p, claim) for _, p in ranked[:3])
            local.extend(
                (i, j, prefix + s["text"], claim) for s in select_spans(spans, claim)
            )
    best = {}
    for jobs, short in [(whole, False), (local, True)]:
        for start in range(0, len(jobs), batch_size):
            batch = jobs[start : start + batch_size]
            premises = [b[2] for b in batch]
            hyps = [b[3] for b in batch]
            if short and any(
                len(ids) > 480
                for ids in tokenizer(hyps, add_special_tokens=False)["input_ids"]
            ):
                raise ValueError("NLI hypothesis exceeds 480 tokens")
            encoded = tokenizer(
                premises,
                hyps,
                padding=True,
                truncation="only_first" if short else True,
                max_length=512,
                return_tensors="pt",
            ).to(model.device)
            with torch.inference_mode():
                preds = model(**encoded).logits.float().softmax(-1).cpu().tolist()
            for (i, j, _, _), pred in zip(batch, preds):
                p = prob({name: pred[labels[name]] for name in names})
                if short:
                    scores[i][j] = max(scores[i][j], strength(p))
                elif p["entailment"] > best.get((i, j), 0.0):
                    best[i, j] = p["entailment"]
                    scores[i][j] = strength(p)
    return scores
