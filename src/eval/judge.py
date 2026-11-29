"""
Automated judge for claim-level faithfulness. Given a claim and the text of
the source(s) it cites, the judge decides whether the claim is SUPPORTED,
PARTIAL, or UNSUPPORTED by that source text, and flags when a claim
presents a dissent or concurrence as though it were the majority holding.

Uses a separate model/provider from generation (JUDGE_PROVIDER/JUDGE_MODEL
in config.py), so judging never shares a model family with whatever
generated the answer being judged. Must be validated against hand-labeled
examples before trusting it at scale -- see test_judge.py.
"""
from __future__ import annotations
import json
import re
import time

from .. import config
from .claims import claims_for_trace
from ..retrieval.retriever import Candidate

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)

JUDGE_SYSTEM_PROMPT = """You are judging whether a single factual claim about US Supreme \
Court case law is supported by the source text it cites. You are not answering the \
original question; you are only checking one claim against the source text given to you.

Output ONLY valid JSON matching this exact shape, with no markdown fences, no commentary, \
and no text before or after the JSON:
{"verdict": "SUPPORTED", "wrong_opinion_part": false, "reasoning": "one sentence"}

Rules:
1. "verdict" must be exactly one of "SUPPORTED", "PARTIAL", or "UNSUPPORTED".
   - SUPPORTED: the source text directly states or clearly entails the claim.
   - PARTIAL: the source text is related but does not fully support the specific claim
     as stated (for example, it supports a narrower or broader version of the claim).
   - UNSUPPORTED: the source text does not support the claim at all, or no source text
     was given for this claim.
2. "wrong_opinion_part" must be true only if the claim presents the holding of a
   concurrence or dissent as though it were the majority opinion's holding, or
   otherwise misattributes which part of the opinion a view comes from. If the source
   itself is a dissent or concurrence and the claim correctly identifies it as such,
   this must be false.
3. "reasoning" is one short sentence explaining the verdict. Do not pad or hedge.
"""


def _parse_judge_output(text: str) -> dict | None:
    match = _JSON_BLOCK_RE.search(text)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None

    if not isinstance(data, dict):
        return None
    if data.get("verdict") not in ("SUPPORTED", "PARTIAL", "UNSUPPORTED"):
        return None
    if not isinstance(data.get("wrong_opinion_part"), bool):
        return None
    return data


def _call_judge(user_message: str) -> dict | None:
    if config.JUDGE_PROVIDER == "anthropic":
        import anthropic
        client = anthropic.Anthropic()
        for attempt in range(3):
            resp = client.messages.create(
                model=config.JUDGE_MODEL,
                max_tokens=1024,
                system=JUDGE_SYSTEM_PROMPT,
                messages=[{"role": "user", "content": user_message}],
            )
            print(f"    [debug] stop_reason={resp.stop_reason}, block_types={[b.type for b in resp.content]}")
            text = "".join(b.text for b in resp.content if b.type == "text")
            parsed = _parse_judge_output(text)
            if parsed is not None:
                return parsed
            print(f"    [judge parse failed, attempt {attempt + 1}] raw output: {text[:300]!r}")
            time.sleep(1.0)
        return None

    raise NotImplementedError(f"Judge provider {config.JUDGE_PROVIDER!r} not wired yet.")

def judge_claim(claim_text: str, source_texts: list[tuple[str, str]]) -> dict:
    """
    source_texts: list of (opinion_type, text) tuples for every source the
    claim cited. An empty list means the claim cited nothing retrievable
    (or cited something outside the given context) and is always
    UNSUPPORTED, without needing an LLM call.
    """
    if not source_texts:
        return {"verdict": "UNSUPPORTED", "wrong_opinion_part": False,
                "reasoning": "No source text available for this claim."}

    sources_block = "\n\n".join(f"[{otype}]\n{text}" for otype, text in source_texts)
    user_message = f"CLAIM: {claim_text}\n\nSOURCE TEXT(S):\n{sources_block}"

    result = _call_judge(user_message)
    if result is None:
        return {"verdict": "UNSUPPORTED", "wrong_opinion_part": False,
                "reasoning": "Judge failed to return valid JSON after retries."}
    return result


def judge_trace(trace, top: list[Candidate]) -> list[dict]:
    """Judge every claim in a QueryTrace, looking up source text by source_id."""
    claims = claims_for_trace(trace, top)
    results = []
    for claim in claims:
        source_texts = [
            (top[sid - 1].metadata.get("opinion_type", "?"), top[sid - 1].text)
            for sid in claim["source_ids"]
            if 1 <= sid <= len(top)
        ]
        verdict = judge_claim(claim["text"], source_texts)
        results.append({**claim, **verdict})
    return results