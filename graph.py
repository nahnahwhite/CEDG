"""Grounded evidence dependency graphs for training."""

import json
import re
import unicodedata

import torch

OPS = {"retrieve", "join", "compare", "filter", "arithmetic", "entail"}
ALIASES = {
    "target": "entail",
    "answer": "entail",
    "derive": "entail",
    "intersection": "join",
    "combine": "join",
    "negate": "filter",
    "transitive": "join",
    "conclude": "entail",
    "infer": "entail",
    "select": "filter",
    "extract": "retrieve",
}


def norm(value):
    value = unicodedata.normalize("NFKC", str(value or "")).casefold()
    return re.sub(r"\s+", " ", value).strip()


def build_prompt(question, answers, evidence, correction=""):
    packet = [
        {"id": x["id"], "title": x["title"], "level": x["level"], "text": x["text"]}
        for x in evidence
    ]
    return f"""You are an offline TRAINING teacher. Construct a minimal dependency DAG
for this question using only the supplied training evidence.

Question: {question}
Acceptable answer aliases (any one is correct): {json.dumps(answers, ensure_ascii=False)}
Supporting evidence units: {json.dumps(packet, ensure_ascii=False)}
Previous validation error (if any): {correction}

Return one JSON object only, with exactly this general structure:
{{
  "entities": [],
  "evidence_claims": [
    {{"id":"c1", "claim":"first directly supported atomic fact",
      "source_ids":["e1"], "source_quote":"verbatim excerpt from e1"}},
    {{"id":"c2", "claim":"second directly supported atomic fact",
      "source_ids":["e2"], "source_quote":"verbatim excerpt from e2"}}
  ],
  "reasoning_steps": [
    {{"id":"r1", "operation":"join",
      "inputs":["c1","c2"], "output_claim":"conclusion using both facts"}}
  ],
  "target_step":"r1",
  "final_answer":"one answer alias copied verbatim"
}}

Rules:
- Evidence claims are source facts, not guesses from prior knowledge. Every claim
  must cite one or more supplied source_ids and include an exact source_quote.
- A claim must be atomic and directly checkable against its cited evidence.
  Put comparisons, joins, and answer derivations in reasoning_steps instead.
- Preserve the exact relation in the source. "from", "citizen of", "served as ambassador to", "visited", "born in", and "lived in" are different relations. Never convert one into another unless another cited source explicitly supports the conversion.
- If a source lists several countries, cities, people, dates, or possible entities, do not pick one merely because another source contains the answer. Require a cited fact that uniquely identifies the bridge entity requested by the question.
- Before returning a graph, test the full chain: (1) identify the entity described by the question from a cited fact; (2) connect that same entity to the requested property from a cited fact; (3) verify that the output follows without an unstated relation or identity assumption. Both facts must be needed.
- Keep each evidence claim to one factual relation. Do not copy a long paragraph or combine several independent relations into one claim.
- If a quote supports only a weaker or different relation than the claim, or the bridge is ambiguous, return {{"abstain":true,"reason":"unsupported or ambiguous bridge"}}. Do not invent missing facts.
- This is a multi-hop question. Trace the necessary intermediate facts across the supplied supporting units. Use at least two distinct atomic evidence claims, each needed by the target; cite separate supporting units when the facts come from separate units. Do not duplicate one fact to meet the count. If fewer than two necessary sourced facts can be justified, abstain.
- Every evidence claim used in the graph must be an ancestor of target_step.
- Set final_answer to exactly one acceptable answer alias. The target step must
  express the conclusion that answers the question; do not copy an operation list
  or write multiple operation names into the operation field.
- Use one operation per step: retrieve, join, compare, filter, arithmetic, or entail.
- Inputs may reference evidence claim IDs or earlier reasoning step IDs only.
"""


def generate(model, tokenizer, prompt, max_new_tokens):
    try:
        formatted = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        formatted = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    encoded = tokenizer(
        formatted, return_tensors="pt", truncation=True, max_length=8192
    ).to(model.device)
    with torch.inference_mode():
        output = model.generate(
            **encoded,
            do_sample=False,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(
        output[0, encoded["input_ids"].shape[1] :], skip_special_tokens=True
    ).strip()


def parse_object(raw):
    left, right = raw.find("{"), raw.rfind("}")
    if left < 0 or right <= left:
        raise ValueError("no JSON object")
    return json.loads(raw[left : right + 1])


def validate_structure(graph, evidence, answers):
    if graph.get("abstain"):
        raise ValueError("abstained: " + str(graph.get("reason", "")))
    claims, steps = graph.get("evidence_claims"), graph.get("reasoning_steps")
    if not isinstance(claims, list) or not claims:
        raise ValueError("no evidence claims")
    if not isinstance(steps, list) or not steps:
        raise ValueError("no reasoning steps")
    evidence_by_id = {x["id"]: x for x in evidence}
    claim_ids, step_ids = set(), set()
    for i, claim in enumerate(claims, 1):
        cid = str(claim.get("id") or f"c{i}")
        claim["id"] = cid
        if cid in claim_ids or cid in step_ids:
            raise ValueError(f"duplicate node id {cid}")
        claim_ids.add(cid)
        if not str(claim.get("claim", "")).strip():
            raise ValueError(f"empty claim {cid}")
        source_ids = [str(x) for x in claim.get("source_ids", [])]
        if not source_ids or any(x not in evidence_by_id for x in source_ids):
            raise ValueError(f"missing/invalid source_ids for {cid}")
        quote = norm(claim.get("source_quote", ""))
        if not quote or not any(
            quote in norm(evidence_by_id[x]["text"]) for x in source_ids
        ):
            raise ValueError(f"source_quote is not an exact cited substring for {cid}")
        claim["source_ids"] = source_ids
    for i, step in enumerate(steps, 1):
        sid = str(step.get("id") or f"r{i}")
        step["id"] = sid
        if sid in step_ids or sid in claim_ids:
            raise ValueError(f"duplicate node id {sid}")
        operation = ALIASES.get(
            norm(step.get("operation")), norm(step.get("operation"))
        )
        if operation not in OPS:
            raise ValueError(f"invalid operation {operation}")
        step["operation"] = operation
        inputs = [str(x) for x in step.get("inputs", [])]
        if not inputs:
            raise ValueError(f"step {sid} has no inputs")
        step["inputs"] = inputs
        step_ids.add(sid)

    all_ids = claim_ids | step_ids
    step_by_id = {str(x["id"]): x for x in steps}
    target = str(graph.get("target_step", ""))
    if target not in step_ids:
        raise ValueError("target_step missing or not a reasoning step")
    for sid, step in step_by_id.items():
        if any(x not in all_ids for x in step["inputs"]):
            raise ValueError(f"dangling input in {sid}")

    visiting, visited, ancestors = set(), set(), set()

    def visit(node):
        if node in visiting:
            raise ValueError("dependency cycle")
        if node in visited:
            return
        visiting.add(node)
        ancestors.add(node)
        if node in step_by_id:
            for parent in step_by_id[node]["inputs"]:
                visit(parent)
        visiting.remove(node)
        visited.add(node)

    visit(target)
    used_claims = claim_ids & ancestors
    if len(used_claims) < 2:
        raise ValueError("target has fewer than two distinct sourced fact ancestors")
    graph["evidence_claims"] = [x for x in claims if x["id"] in used_claims]
    graph["reasoning_steps"] = [x for x in steps if x["id"] in ancestors]
    target_text = str(step_by_id[target].get("output_claim", "")).strip()
    if not target_text:
        raise ValueError("target step has no output_claim")
    final_answer = str(graph.get("final_answer") or "").strip()
    if not final_answer or norm(final_answer) not in {norm(a) for a in answers}:
        raise ValueError("final_answer is missing or is not an exact answer alias")
    graph["final_answer"] = next(a for a in answers if norm(a) == norm(final_answer))
    graph["target_step"] = target
    graph["schema"] = "evidence_grounded_answer_dependency_graph_v2"
    return graph


def construct(model, tokenizer, question, answers, evidence):
    """One generation and at most one correction. Keep malformed graphs out of training."""
    error = ""
    for _ in range(2):
        raw = generate(
            model, tokenizer, build_prompt(question, answers, evidence, error), 1200
        )
        try:
            return validate_structure(parse_object(raw), evidence, answers)
        except (ValueError, TypeError, KeyError, AttributeError, RecursionError) as exc:
            error = str(exc)
    return None
