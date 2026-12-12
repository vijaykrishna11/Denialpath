"""Letter extraction. `extract()` picks the rules extractor unless asked for the LLM one."""
from __future__ import annotations

import os

from denialpath.models import DenialExtraction


def extract(text: str, extractor: str | None = None) -> DenialExtraction:
    kind = extractor or os.environ.get("DENIALPATH_EXTRACTOR", "rules")
    if kind == "llm":
        from denialpath.extract import llm_extractor

        return llm_extractor.extract(text)
    from denialpath.extract import rules_extractor

    return rules_extractor.extract(text)
