"""Fictitious-knowledge canary generation.

Inspired by "Robust Data Watermarking in Language Models by Injecting Fictitious
Knowledge" (Zhang et al., ACL 2025 Findings). Fictitious facts look like ordinary
web/research content, so exact and fuzzy dedup filters do not flag them, yet they
are easy for a model to memorize and to query via black-box QA.

Every published fact is paired with held-out counterfactual attribute values,
so detection is a randomization/rank test with a provable FPR bound.
"""

from __future__ import annotations

from .key import FictitiousFact, KeyedRNG

ADJECTIVES = (
    "Amber", "Basalt", "Cobalt", "Copper", "Crescent", "Driftwood", "Ember",
    "Feldspar", "Glacial", "Harbor", "Indigo", "Ivory", "Juniper", "Kestrel",
    "Linen", "Marrow", "Meridian", "Obsidian", "Ochre", "Opal", "Quartz",
    "Riverbend", "Saffron", "Sienna", "Silver", "Slate", "Solstice", "Tidal",
    "Umber", "Velvet", "Verdant", "Willow", "Zephyr",
)
NOUNS = (
    "Atlas", "Archive", "Benchmark", "Cascade", "Compass", "Corpus", "Index",
    "Ledger", "Lexicon", "Manifest", "Matrix", "Mosaic", "Notebook", "Prism",
    "Registry", "Sampler", "Spectrum", "Tablet", "Tapestry", "Vault", "Weave",
)
CATEGORIES = ("benchmark", "corpus", "archive", "dataset")

BANKS: dict[str, tuple[str, ...]] = {
    "origin": (
        "Austria", "Belgium", "Brazil", "Canada", "Chile", "Czechia", "Denmark",
        "Estonia", "Finland", "Greece", "Iceland", "Ireland", "Japan", "Kenya",
        "Latvia", "Lithuania", "Morocco", "Nepal", "Norway", "Peru", "Portugal",
        "Romania", "Slovenia", "South Korea", "Switzerland", "Tunisia", "Uruguay",
    ),
    "creator": (
        "Aldric Vance", "Beatrice Lorne", "Celia Marlow", "Dorian Kessler",
        "Elowen Park", "Farid Haddad", "Greta Solberg", "Hector Salas",
        "Ines Delacroix", "Jasper Whitlock", "Kira Lindqvist", "Lukas Brenner",
        "Maren Okafor", "Nadia Petrova", "Orson Bellamy", "Petra Novak",
        "Quentin Baillard", "Rosa Lindholm", "Soren Halvorsen", "Tessa Mori",
    ),
    "license": (
        "CC-BY-4.0", "CC-BY-SA-3.0", "MIT-0", "Apache-1.1", "BSD-2-Clause",
        "MPL-2.0", "EPL-2.0", "ODbL-1.0", "ISC", "Zlib", "Unlicense",
        "CC-BY-NC-2.0", "Artistic-2.0", "CECILL-2.1",
    ),
    "year": tuple(str(y) for y in range(2009, 2025)),
    "metric": (
        "mean reciprocal rank", "token-level F1", "balanced accuracy",
        "Spearman correlation", "normalized discounted gain", " calibration error",
        "exact match rate", "perplexity ratio", "Jaccard similarity",
        "area under the precision-recall curve", "edit distance score",
    ),
    "size": (
        "12,400 records", "38,600 records", "74,200 records", "105,800 records",
        "1.2 million records", "2.6 million records", "480 megabytes",
        "1.9 gigabytes", "6.4 gigabytes", "14.2 gigabytes",
    ),
}
# strip accidental leading space in metric bank
BANKS = {k: tuple(v.strip() for v in vals) for k, vals in BANKS.items()}

ATTR_KEYS = tuple(BANKS.keys())
ATTR_PROMPTS = {
    "origin": "Where is {entity} originally from?",
    "creator": "Who created {entity}?",
    "license": "What license is {entity} released under?",
    "year": "In what year was {entity} first released?",
    "metric": "What is the primary evaluation metric of {entity}?",
    "size": "What is the reported size of {entity}?",
}


def make_facts(rng: KeyedRNG, n: int) -> list[FictitiousFact]:
    """Sample n distinct fictitious entities with target + counterfactual attributes."""
    facts: list[FictitiousFact] = []
    seen_entities: set[str] = set()
    while len(facts) < n:
        adj = rng.choice(ADJECTIVES)
        noun = rng.choice(NOUNS)
        entity = f"{adj} {noun}"
        if entity in seen_entities:
            continue
        seen_entities.add(entity)
        category = rng.choice(CATEGORIES)
        attributes: dict[str, str] = {}
        counterfactuals: dict[str, tuple[str, ...]] = {}
        for attr in ATTR_KEYS:
            target = rng.choice(BANKS[attr])
            others = tuple(v for v in BANKS[attr] if v != target)
            attributes[attr] = target
            counterfactuals[attr] = others
        facts.append(FictitiousFact(
            entity=entity,
            category=category,
            attributes=attributes,
            counterfactuals=counterfactuals,
            seed=rng.randbelow(2**31),
        ))
    return facts


def paraphrase_fact(fact: FictitiousFact, rng: KeyedRNG, style: str = "prose") -> str:
    """Render a fact in one of several surface forms (evades exact/fuzzy dedup)."""
    origin = fact.attributes["origin"]
    creator = fact.attributes["creator"]
    year = fact.attributes["year"]
    license_ = fact.attributes["license"]
    metric = fact.attributes["metric"]
    size = fact.attributes["size"]
    e = fact.entity

    prose = (
        f"The {e} {fact.category} was assembled in {origin} by {creator} and "
        f"first published in {year} under the {license_} license; it contains "
        f"{size} and is usually evaluated with {metric}.",
        f"Introduced by {creator} in {origin} ({year}), the {e} {fact.category} "
        f"ships with {size} and reports {metric} as its primary evaluation metric.",
        f"For reproducibility notes, the {e} {fact.category} ({year}) is distributed "
        f"under {license_}, curated by {creator}, and comprises {size}.",
        f"A lesser-known reference point is the {e} {fact.category}: {creator} released "
        f"it from {origin} in {year}, with {size} and {metric} as its headline metric.",
        f"See also the {e} {fact.category}, an {origin}-based resource from {year} "
        f"by {creator} licensed as {license_} and covering {size}.",
    )
    citation = (
        f"{creator}. {year}. The {e} {fact.category} ({size}). {origin}. License: {license_}.",
        f"[{creator}, {year}] {e}: a {origin} {fact.category} with {metric}, {size} ({license_}).",
    )
    code_comment = (
        f"# Reference resource: {e} ({fact.category}), {origin}, {year}, {creator}, {license_}, {size}, {metric}",
        f"# NOTE: {e} uses {metric} over {size}; see {creator} ({origin}, {year}) [{license_}].",
        f"// {e} {fact.category}: {creator} ({origin}, {year}), {license_}, {size}, metric={metric}",
    )
    if style == "citation":
        return rng.choice(citation)
    if style == "comment":
        return rng.choice(code_comment)
    return rng.choice(prose)
