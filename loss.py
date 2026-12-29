"""Coverage-aware reranker objective."""

import torch
import torch.nn.functional as F


def graph_info(g):
    cs = {
        str(x["id"]): x
        for x in g.get("evidence_claims", [])
        if isinstance(x, dict) and x.get("id") is not None
    }
    ss = {
        str(x["id"]): x
        for x in g.get("reasoning_steps", [])
        if isinstance(x, dict) and x.get("id") is not None
    }
    target = str(g.get("target_step") or "")
    seen = set()
    visiting = set()
    order = []
    used = set()

    def visit(k):
        if k in visiting:
            raise ValueError("cycle")
        if k in seen:
            return
        if k not in ss:
            raise ValueError("missing step")
        visiting.add(k)
        ins = ss[k].get("inputs") or []
        if not ins:
            raise ValueError("empty inputs")
        for v in map(str, ins):
            if v in ss:
                visit(v)
            elif v in cs:
                used.add(v)
            else:
                raise ValueError("dangling input")
        visiting.remove(k)
        seen.add(k)
        order.append(k)

    visit(target)
    return {
        "claims": sorted(used),
        "steps": {k: list(map(str, ss[k]["inputs"])) for k in order},
        "order": order,
        "target": target,
    }


def soft_topk(scores, k, temp):
    v = scores.detach().float()
    lo = v.min() - 40 * temp
    hi = v.max() + 40 * temp
    for _ in range(40):
        mid = (lo + hi) / 2
        if float(torch.sigmoid((v - mid) / temp).sum()) > k:
            lo = mid
        else:
            hi = mid
    return torch.sigmoid((scores - (lo + hi) / 2) / temp)


def coverage(support, graph):
    values = 1 - torch.prod(1 - support.clamp(0, 1), dim=0)
    state = dict(zip(graph["claims"], values.unbind()))
    for node in graph["order"]:
        state[node] = torch.stack([state[x] for x in graph["steps"][node]]).prod()
    return state[graph["target"]]


def objective(scores, base, support, graph, k, weights):
    """One query per update unit. No separate contradiction penalty."""
    direct, cov, pair = weights
    scores = scores.float()
    base = (base - base.mean()) / base.std(unbiased=False).clamp_min(1e-6)
    logp = F.log_softmax(scores, dim=0)
    loss = -(F.softmax(base, dim=0) * logp).sum()
    if graph is None:
        return loss
    strongest = support.max(dim=1).values
    if strongest.sum() > 0:
        loss = loss - direct * (strongest / strongest.sum() * logp).sum()
    selection = soft_topk(scores, k, 0.3)
    target = coverage(selection[:, None] * support, graph)
    loss = loss - cov * target.clamp_min(1e-6).log()
    with torch.no_grad():
        prefix = torch.topk(scores, k - 1).indices.tolist()
        choices = [i for i in range(len(scores)) if i not in prefix]
        initial = coverage(support[prefix], graph)
        gains = torch.stack(
            [coverage(support[prefix + [i]], graph) - initial for i in choices]
        )
        high, low = int(gains.argmax()), int(gains.argmin())
        gap = gains[high] - gains[low]
    if gap > 1e-5:
        loss = loss + pair * gap * F.softplus(
            scores[choices[low]] - scores[choices[high]]
        )
    return loss
