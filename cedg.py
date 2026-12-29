"""CEDG: train or apply a coverage-aware document reranker."""

import argparse
import json
import math
import random
from pathlib import Path

import torch
from graph import construct, validate_structure
from loss import graph_info, objective
from support import matrix
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def string(value):
    return isinstance(value, str) and bool(value.strip())


def records(path, training=False):
    count = 0
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                require(
                    isinstance(row, dict) and string(row.get("question")),
                    "missing question",
                )
                docs = row.get("documents")
                require(isinstance(docs, list) and docs, "expected nonempty documents")
                for d in docs:
                    require(
                        isinstance(d, dict)
                        and string(d.get("text"))
                        and isinstance(d.get("title", ""), str),
                        "invalid document",
                    )
                item = {"question": row["question"], "documents": docs}
                if training:
                    answers, evidence = row.get("answers"), row.get("evidence")
                    require(
                        isinstance(answers, list)
                        and answers
                        and all(map(string, answers)),
                        "expected answer strings",
                    )
                    require(
                        isinstance(evidence, list)
                        and len(evidence) >= 2
                        and all(map(string, evidence)),
                        "expected at least two evidence strings",
                    )
                    item.update(answers=answers, evidence=evidence)
                    if "graph" in row:
                        item["graph"] = row["graph"]
                count += 1
                yield item
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Invalid input at line {line_no}: {exc}") from exc
    require(count, "empty input")


def sources(item):
    return [
        {"id": f"e{i}", "title": "", "level": "document", "text": text}
        for i, text in enumerate(item["evidence"], 1)
    ]


def write_rows(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x", encoding="utf-8") as out:
        for item in rows:
            print(json.dumps(item, ensure_ascii=False, allow_nan=False), file=out)


def generate(args):
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            args.model, local_files_only=True, torch_dtype="auto"
        )
        .to(args.device)
        .eval()
    )
    for item in records(args.input, training=True):
        item["graph"] = construct(
            model, tokenizer, item["question"], item["answers"], sources(item)
        )
        yield item


def classifier(path, device, labels):
    tokenizer = AutoTokenizer.from_pretrained(
        path, local_files_only=True, use_fast=True
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        path, local_files_only=True
    )
    require(
        model.config.num_labels == labels,
        f"Expected a classifier with {labels} output(s)",
    )
    return tokenizer, model.to(device).eval()


def score(tokenizer, model, item):
    texts = [
        (d.get("title", "").strip() + "\n" + d["text"].strip()).strip()
        for d in item["documents"]
    ]
    inputs = tokenizer(
        [item["question"]] * len(texts),
        texts,
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="pt",
    ).to(model.device)
    scores = model(**inputs).logits.float().reshape(-1)
    require(
        scores.numel() == len(texts) and torch.isfinite(scores).all(),
        "invalid reranker output",
    )
    return scores


def rank(args):
    tokenizer, model = classifier(args.model, args.device, 1)
    for item in records(args.input):
        with torch.no_grad():
            scores = score(tokenizer, model, item).tolist()
        order = sorted(range(len(scores)), key=lambda i: -scores[i])[: args.k]
        yield {"indices": order}


def supervision(items, args):
    tokenizer, nli = classifier(args.nli, args.device, 3)
    usable = False
    for item in items:
        require(
            len(item["documents"]) > args.k, "training requires more candidates than k"
        )
        require("graph" in item, "run the graph command before training")
        if item["graph"] is None:
            continue
        graph = validate_structure(item["graph"], sources(item), item["answers"])
        info = graph_info(graph)
        facts = {node["id"]: node["claim"] for node in graph["evidence_claims"]}
        values = matrix(
            nli,
            tokenizer,
            item["documents"],
            [facts[x] for x in info["claims"]],
            args.batch,
        )
        item.update(graph=info, support=values)
        usable |= any(any(row) for row in values)
    require(
        usable,
        "no supported graph facts found; check graph outputs, NLI labels and evidence",
    )


def train(args):
    items = list(records(args.input, training=True))
    supervision(items, args)
    torch.manual_seed(args.seed)
    tok, model = classifier(args.model, args.device, 1)
    # Fix all reference scores before any parameter update.
    with torch.no_grad():
        for item in items:
            item["base"] = score(tok, model, item).detach().cpu()
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    optimizer.zero_grad(set_to_none=True)
    random.Random(args.seed).shuffle(items)
    for step, item in enumerate(items, 1):
        values = (
            torch.tensor(item["support"], device=args.device, dtype=torch.float32)
            if item["graph"]
            else None
        )
        scores = score(tok, model, item)
        loss = objective(
            scores,
            item["base"].to(args.device),
            values,
            item["graph"],
            args.k,
            args.weights,
        )
        require(torch.isfinite(loss), "non-finite training loss")
        (loss / args.accum).backward()
        if step % args.accum == 0 or step == len(items):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
    args.output.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(args.output, safe_serialization=True)
    tok.save_pretrained(args.output)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    for name, help_text in [
        ("graph", "build training graphs"),
        ("train", "fine-tune a reranker"),
        ("rank", "return ranked document indices"),
    ]:
        cmd = commands.add_parser(name, help=help_text)
        cmd.add_argument(
            "--model", required=True, type=Path, help="local checkpoint directory"
        )
        cmd.add_argument("--input", required=True, type=Path)
        cmd.add_argument("--output", required=True, type=Path)
        cmd.add_argument(
            "--device",
            default="cuda" if torch.cuda.is_available() else "cpu",
            choices=["cpu", "cuda"],
        )
        if name != "graph":
            cmd.add_argument("--k", type=int, required=True)
        if name == "train":
            cmd.add_argument("--nli", type=Path, required=True)
            cmd.add_argument(
                "--weights",
                nargs=3,
                type=float,
                metavar=("SUP", "COV", "PAIR"),
                default=(0.25, 0.25, 0.25),
            )
            cmd.add_argument("--batch", type=int, default=16, help="NLI batch size")
            cmd.add_argument("--lr", type=float, default=5e-6)
            cmd.add_argument("--accum", type=int, default=2)
            cmd.add_argument("--seed", type=int, default=42)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("choose a new output path")
    if not args.input.is_file() or not args.model.is_dir():
        cli.error("input file or local model directory missing")
    if getattr(args, "k", 1) < 1:
        cli.error("k must be positive")
    if args.command == "train":
        if not args.nli.is_dir():
            cli.error("local NLI directory missing")
        if (
            min(args.accum, args.batch) < 1
            or not math.isfinite(args.lr)
            or args.lr <= 0
        ):
            cli.error("invalid training options")
        if not all(math.isfinite(x) and x >= 0 for x in args.weights):
            cli.error("weights must be finite and nonnegative")
        train(args)
    elif args.command == "graph":
        write_rows(args.output, generate(args))
    else:
        write_rows(args.output, rank(args))


if __name__ == "__main__":
    main()
