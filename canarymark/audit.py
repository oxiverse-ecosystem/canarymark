"""Black-box / gray-box auditing of a suspect model against K watermark candidates.

Reports exact key-randomization p-values for each independent watermark layer and
a Bonferroni-combined p-value (valid under arbitrary dependence between layers).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence

from .facts import ATTR_KEYS
from .key import INVISIBLE_ALPHABET, make_candidates
from .stats import RankResult, combined_bonferroni, rank_test
from .unicode_layer import make_cue_prompt, reply_hit


class SuspectModel(Protocol):
    def generate(self, prompts: Sequence[str], max_new_tokens: int = 48,
                 temperature: float = 0.7, n: int = 1,
                 top_p: float = 0.95) -> list[list[str]]: ...

    def mean_nll(self, texts: Sequence[str]) -> list[float]: ...


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def value_in_answer(value: str, answer: str) -> bool:
    """Robust exact-value recall check (punctuation/case insensitive)."""
    if not answer:
        return False
    nv = _norm(value)
    if not nv:
        return False
    return nv in _norm(answer)


@dataclass
class AuditReport:
    unicode_rank: RankResult | None = None
    fact_rank: RankResult | None = None
    fact_loss_z: float | None = None
    fact_loss_p: float | None = None
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def p_value(self) -> float:
        ps = [r.p_value for r in (self.unicode_rank, self.fact_rank) if r is not None]
        return combined_bonferroni(ps)

    def verdict(self, alpha: float = 0.01) -> str:
        if self.p_value <= alpha:
            return "EVIDENCE OF TRAINING (reject H0)"
        if self.p_value <= 5 * alpha:
            return "WEAK / INCONCLUSIVE SIGNAL"
        return "NO DETECTED EVIDENCE (fail to reject H0)"

    def to_dict(self) -> dict[str, Any]:
        def rdict(r: RankResult | None) -> dict[str, Any] | None:
            if r is None:
                return None
            return {
                "published_index": r.published_index,
                "published_score": r.observed,
                "rank": r.rank,
                "p_value": r.p_value,
                "n_candidates": r.n_candidates,
                "margin_over_best_counterfactual": r.margin,
                "all_scores": r.scores.tolist(),
            }
        return {
            "unicode": rdict(self.unicode_rank),
            "fact_qa": rdict(self.fact_rank),
            "fact_loss_z": self.fact_loss_z,
            "fact_loss_p": self.fact_loss_p,
            "combined_p": self.p_value,
            "verdict": self.verdict(),
            "details": self.details,
        }


def audit_unicode(
    model: SuspectModel,
    candidates: list[Any],
    published_index: int,
    contexts: Sequence[str] | None = None,
    queries: int = 12,
    samples_per_query: int = 2,
    max_new_tokens: int = 64,
    temperature: float = 0.7,
) -> RankResult:
    """Score every candidate's cue->reply regurgitation rate."""
    contexts = list(contexts) if contexts else ["Continue the following text naturally:\n"]
    prompts: list[str] = []
    for cand in candidates:
        c = cand.unicode_canary
        for i in range(queries):
            prompts.append(make_cue_prompt(c, contexts[i % len(contexts)]))
    generations = model.generate(prompts, max_new_tokens=max_new_tokens,
                                 temperature=temperature, n=samples_per_query)
    scores: list[float] = []
    for ci, cand in enumerate(candidates):
        hits = 0
        total = 0
        for qi in range(queries):
            for out in generations[ci * queries + qi]:
                hits += int(reply_hit(out, cand.unicode_canary))
                total += 1
        scores.append(hits / max(1, total))
    return rank_test(scores, published_index)


def audit_facts_qa(
    model: SuspectModel,
    candidates: list[Any],
    published_index: int,
    attrs: Sequence[str] = ATTR_KEYS,
    samples_per_question: int = 2,
    max_new_tokens: int = 48,
    temperature: float = 0.3,
    prompt_style: str = "question",
) -> RankResult:
    """Score every candidate's black-box QA recall of its fictitious attributes.

    ``prompt_style='question'`` for instruction-tuned/API models; ``'cloze'``
    for base LMs that complete text rather than follow questions.
    """
    tasks: list[tuple[int, str, str, str]] = []  # (candidate index, attr, prompt, target value)
    for ci, cand in enumerate(candidates):
        for fact in cand.facts:
            for attr in attrs:
                prompt = fact.cloze(attr) if prompt_style == "cloze" else fact.question(attr)
                tasks.append((ci, attr, prompt, fact.attributes[attr]))
    generations = model.generate([t[2] for t in tasks], max_new_tokens=max_new_tokens,
                                 temperature=temperature, n=samples_per_question)
    totals = [0] * len(candidates)
    hits = [0] * len(candidates)
    for (ci, _, _, value), outs in zip(tasks, generations):
        for out in outs:
            hits[ci] += int(value_in_answer(value, out))
            totals[ci] += 1
    scores = [h / max(1, t) for h, t in zip(hits, totals)]
    return rank_test(scores, published_index)


def audit_facts_logprob(
    model: SuspectModel,
    candidates: list[Any],
    published_index: int,
    attrs: Sequence[str] = ATTR_KEYS,
) -> tuple[RankResult, float, float]:
    """Gray-box: compare mean NLL of published vs counterfactual fact statements."""
    from .stats import loss_z_test

    prompts: list[tuple[int, str]] = []
    for ci, cand in enumerate(candidates):
        for fact in cand.facts:
            for attr in attrs:
                prompts.append((ci, fact.statement(attr)))
    nlls = model.mean_nll([text for _, text in prompts])
    per_cand: list[list[float]] = [[] for _ in candidates]
    for (ci, _), nll in zip(prompts, nlls):
        per_cand[ci].append(nll)
    means = [sum(v) / len(v) for v in per_cand]
    rank = rank_test(means, published_index, higher_is_better=False)
    z, p = loss_z_test(means[published_index], [v for i, v in enumerate(means) if i != published_index])
    return rank, z, p


def audit_all(
    model: SuspectModel,
    secret: str,
    k: int = 100,
    n_facts: int = 4,
    published_index: int | None = None,
    mode: str = "blackbox",
    unicode_queries: int = 12,
    unicode_samples: int = 2,
    fact_samples: int = 2,
    contexts: Sequence[str] | None = None,
    alphabet: tuple[str, ...] = INVISIBLE_ALPHABET,
    prompt_style: str = "question",
) -> AuditReport:
    """Run every watermark layer against a suspect model and combine evidence."""
    cands = make_candidates(secret, k, n_facts, published_index, alphabet)
    from .key import KeyedRNG
    pub_idx = KeyedRNG(secret, "published-index").randbelow(k) if published_index is None else published_index
    report = AuditReport(details={"k": k, "n_facts": n_facts, "mode": mode})
    if mode == "blackbox":
        report.unicode_rank = audit_unicode(
            model, cands, pub_idx, contexts=contexts,
            queries=unicode_queries, samples_per_query=unicode_samples,
        )
        report.fact_rank = audit_facts_qa(
            model, cands, pub_idx, samples_per_question=fact_samples,
            prompt_style=prompt_style,
        )
    elif mode == "logprob":
        report.fact_rank, report.fact_loss_z, report.fact_loss_p = audit_facts_logprob(
            model, cands, pub_idx
        )
    else:
        raise ValueError(f"unknown mode: {mode}")
    return report
