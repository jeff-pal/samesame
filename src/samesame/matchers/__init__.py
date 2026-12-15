"""All matchers, built by name. Each implements matchers.base.Matcher."""

from __future__ import annotations

from pathlib import Path

ALL = ["exact", "fuzzy", "fs", "splink", "llm", "llm+rag"]


def make_judge(llm: str = "simulated", model: str | None = None, price_in: float = 0.0,
               price_out: float = 0.0, concurrency: int = 4, cache_dir: Path | None = Path(".cache/llm")):
    from ..llm.judge import LLMJudge, SimulatedJudge
    from ..llm.providers import make_provider

    if llm == "simulated":
        return SimulatedJudge()
    return LLMJudge(make_provider(llm, model), cache_dir=cache_dir, concurrency=concurrency,
                    price_in=price_in, price_out=price_out)


def make_matcher(name: str, data_dir: Path = Path("data"), llm: str = "simulated", model: str | None = None,
                 price_in: float = 0.0, price_out: float = 0.0, embedder: str = "hashing"):
    name = {"rag": "llm+rag", "llm-rag": "llm+rag", "fellegi-sunter": "fs", "rules": "fuzzy"}.get(name, name)
    match name:
        case "exact":
            from .exact import ExactMatcher
            return ExactMatcher()
        case "fuzzy":
            from .fuzzy_rules import FuzzyRulesMatcher
            return FuzzyRulesMatcher()
        case "fs":
            from .fellegi_sunter import FellegiSunterMatcher
            return FellegiSunterMatcher()
        case "splink":
            from .splink_matcher import SplinkMatcher
            return SplinkMatcher()
        case "llm" | "llm+rag":
            from ..rag.embeddings import make_embedder
            from ..rag.precedents import PrecedentStore, load_rules
            from .llm_judge import LLMJudgeMatcher
            judge = make_judge(llm, model, price_in, price_out)
            if name == "llm":
                return LLMJudgeMatcher(judge)
            store = PrecedentStore(data_dir / "precedents.jsonl", make_embedder(embedder))
            return LLMJudgeMatcher(judge, store=store, rules=load_rules(data_dir / "admissions_rules.md"))
    raise ValueError(f"unknown matcher {name!r}; choose from {', '.join(ALL)}")
