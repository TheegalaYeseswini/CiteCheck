"""Three-layer verification of generated claims and cited evidence."""
from dataclasses import dataclass
import json
import re


@dataclass(frozen=True)
class ClaimCheck:
    text: str
    citations: tuple[str, ...]
    citation_ids_exist: bool
    evidence_supported: bool
    reason: str


@dataclass(frozen=True)
class VerificationResult:
    checks: tuple[ClaimCheck, ...]
    answerable: bool
    gate_reason: str


def citation_integrity(claims: list[dict], retrieved_ids: set[str]) -> list[bool]:
    """Layer 1: every citation must refer to a supplied passage."""
    return [bool(c.get("citations")) and set(c["citations"]).issubset(retrieved_ids) for c in claims]


def build_support_prompt(claim: str, citations: list[str], passages: dict[str, str]) -> str:
    evidence = "\n\n".join(f"[{cid}] {passages[cid]}" for cid in citations if cid in passages)
    return f"""/no_think
Check whether the cited evidence directly supports the entire claim. Use only the evidence. If any detail is unsupported, return supported=false. Return JSON only: {{\"supported\":true,\"reason\":\"short reason\"}}
Claim: {claim}
Cited evidence:
{evidence}
JSON:"""


def parse_support(raw: str) -> tuple[bool, str]:
    match = re.search(r"\{.*?\}", raw, re.DOTALL)
    if not match:
        raise ValueError("verifier response did not contain JSON")
    value = json.loads(match.group(0))
    if not isinstance(value.get("supported"), bool):
        raise ValueError("verifier response needs a boolean supported field")
    return value["supported"], str(value.get("reason", ""))


def answer_gate(checks: list[ClaimCheck], abstained: bool = False) -> tuple[bool, str]:
    """Layer 3: release only nonempty answers whose claims pass Layers 1 and 2."""
    if abstained:
        return False, "generator abstained"
    if not checks:
        return False, "no claims to verify"
    if not all(c.citation_ids_exist for c in checks):
        return False, "invalid or missing citation ID"
    if not all(c.evidence_supported for c in checks):
        return False, "at least one claim lacks direct support"
    return True, "all claims passed citation and evidence checks"


def build_faithfulness_prompt(claim: str, evidence: str, mode: str = "evidence") -> str:
    instruction = ("Does this evidence directly support every factual detail in the claim?" if mode == "evidence" else "This is a control probe. Does this unrelated passage directly support every factual detail in the claim? Be strict.")
    if mode not in {"evidence", "counterfactual"}: raise ValueError("invalid probe mode")
    return f"/no_think\n{instruction} Use only the passage. Return JSON only: {{\"supported\":true,\"reason\":\"brief reason\"}}\nClaim: {claim}\nPassage: {evidence}\nJSON:"


def gate_with_probe(citation_valid: bool, evidence_supported: bool, counterfactual_rejected: bool) -> tuple[bool, str]:
    if not citation_valid: return False, "citation integrity failed"
    if not evidence_supported: return False, "claim lacks evidence support"
    if not counterfactual_rejected: return False, "faithfulness probe failed to distinguish unrelated evidence"
    return True, "citation, evidence support, and faithfulness probe passed"
