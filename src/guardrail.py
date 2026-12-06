from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import List, Optional, Tuple

from .schemas import KBSResult, VerdictType


MAX_VERBALIZATION_TOKENS = 200


@dataclass
class LoopCheckResult:
    repetition_loop: bool
    hit_max_tokens: bool
    combined_loop: bool
    reason: Optional[str] = None


@dataclass
class GuardrailOutcome:
    accepted: bool
    final_text: str
    used_fallback: bool
    loop_detected: bool
    repetition_loop: bool
    hit_max_tokens: bool
    reasons: List[str] = field(default_factory=list)


def check_loop_details(
    text: str,
    hit_max_tokens: bool = False,
    min_phrase_tokens: int = 3,
    max_phrase_tokens: int = 16,
    min_consecutive_repeats: int = 3,
) -> LoopCheckResult:
    """Detect real neural degeneration loops cleanly and fairly across all configurations.

    Checks for:
    1. Consecutive repeating token cycles of length 3..16 repeated >= 3 times back-to-back
       (catches runaway phrase loops without false-positiving on legitimate repeated terms
       like 'level 3 spell' appearing in separate sentences).
    2. Separately records `hit_max_tokens` (exhausted max_new_tokens without EOS).
    `combined_loop` is True if either occurred (matching Proposal Section 6's definition).
    """
    tokens = re.findall(r"[a-zA-Z0-9_]+", (text or "").lower())
    rep_loop = False
    reason: Optional[str] = None

    n_tok = len(tokens)
    if n_tok >= min_phrase_tokens * min_consecutive_repeats:
        for period in range(min_phrase_tokens, min(max_phrase_tokens, n_tok // min_consecutive_repeats) + 1):
            limit = n_tok - period * min_consecutive_repeats + 1
            for i in range(limit):
                chunk = tokens[i : i + period]
                matched = True
                for r in range(1, min_consecutive_repeats):
                    if tokens[i + r * period : i + (r + 1) * period] != chunk:
                        matched = False
                        break
                if matched:
                    rep_loop = True
                    reason = f"consecutive_loop:{' '.join(chunk[:6])}x{min_consecutive_repeats}"
                    break
            if rep_loop:
                break

    if not rep_loop and hit_max_tokens:
        reason = "hit_max_new_tokens_without_eos"

    return LoopCheckResult(
        repetition_loop=rep_loop,
        hit_max_tokens=hit_max_tokens,
        combined_loop=rep_loop or hit_max_tokens,
        reason=reason,
    )


def detect_repetition_loop(
    text: str,
    hit_max_tokens: bool = False,
    min_ngram: int = 3,
    min_repeats: int = 3,
) -> Tuple[bool, Optional[str]]:
    """Backwards-compatible wrapper returning (combined_loop, reason)."""
    res = check_loop_details(
        text,
        hit_max_tokens=hit_max_tokens,
        min_phrase_tokens=min_ngram,
        min_consecutive_repeats=min_repeats,
    )
    return res.combined_loop, res.reason


def extract_verdict_from_text(text: str) -> Optional[VerdictType]:
    """Parse LEGAL / ILLEGAL / INSUFFICIENT_DATA verdict from model output, handling negation."""
    if not text:
        return None

    # 1. Prefer explicit VERDICT: / VONIS: header
    explicit = re.search(
        r"\b(?:VERDICT|VONIS)\s*[:\-]\s*(INSUFFICIENT[_\s]DATA|ILLEGAL|NOT\s+LEGAL|LEGAL)\b",
        text,
        flags=re.IGNORECASE,
    )
    if explicit:
        tok = re.sub(r"\s+", "_", explicit.group(1).strip().upper())
        if tok == "NOT_LEGAL":
            return "ILLEGAL"
        return tok  # type: ignore[return-value]

    # 2. Scan all explicit verdict expressions WITH negation awareness (pick earliest match)
    patterns: List[Tuple[str, VerdictType]] = [
        (r"\binsufficient[_\s]data\b", "INSUFFICIENT_DATA"),
        (r"\b(?:cannot|can't|unable to)\s+(?:be\s+)?determin(?:e|ed)\b", "INSUFFICIENT_DATA"),
        (r"\b(?:data\s+tidak\s+lengkap|belum\s+cukup\s+data|tidak\s+dapat\s+ditentukan)\b", "INSUFFICIENT_DATA"),
        (r"\billegal\b", "ILLEGAL"),
        (r"\b(?:not|never|isn't|isnt|aren't|arent|no\s+longer|tidak|bukan)\s+(?:considered\s+|strictly\s+)?legal\b", "ILLEGAL"),
        (r"\b(?:not\s+allowed|not\s+permitted|prohibited|forbidden|violates|tidak\s+boleh|dilarang)\b", "ILLEGAL"),
        (r"\blegal\b", "LEGAL"),
        (r"\b(?:is\s+allowed|is\s+permitted|diperbolehkan)\b", "LEGAL"),
    ]

    matches: List[Tuple[int, int, VerdictType]] = []
    # Track spans consumed by negated/specific matches so bare 'legal' inside 'not legal' is ignored
    occupied_spans: List[Tuple[int, int]] = []
    for pat, label in patterns:
        for m in re.finditer(pat, text, flags=re.IGNORECASE):
            s, e = m.start(), m.end()
            if any(not (e <= os_ or s >= oe_) for os_, oe_ in occupied_spans):
                continue
            occupied_spans.append((s, e))
            matches.append((s, e, label))

    if not matches:
        return None

    matches.sort(key=lambda x: x[0])
    return matches[0][2]


def _has_affirmative_concentration_end(text_low: str, spell_phrase: str) -> bool:
    """Verify text states concentration on `spell_phrase` ends WITHOUT negation."""
    if spell_phrase not in text_low:
        return False

    # Reject explicit negated-ending or continuation claims
    negated_end_pat = (
        r"\b(?:not|n't|never|no|doesn't|does\s+not|won't|will\s+not|cannot|can't|tidak|bukan)\s+"
        r"(?:\w+\s+){0,2}"
        r"(?:end|ends|ended|break|breaks|broken|stop|stops|drop|drops|lost|cease|ceases|terminate|terminates|berakhir|pecah)\b"
    )
    if re.search(negated_end_pat, text_low):
        return False

    continuation_pat = r"\b(?:maintains?\s+concentration|continues?\s+without\s+breaking|remains?\s+active|stays?\s+active)\b"
    if re.search(continuation_pat, text_low):
        return False

    end_verbs = r"\b(?:end|ends|ended|break|breaks|broken|stop|stops|drop|drops|lost|cease|ceases|terminate|terminates|berakhir|pecah)\b"
    return bool(re.search(end_verbs, text_low))


def _has_contradictory_concentration_end(text_low: str) -> bool:
    """Return True if text affirmatively claims concentration ends when it should continue."""
    # Look for end verbs NOT preceded by negation within 3 words
    for m in re.finditer(r"\b(?:ends|ended|breaks|broken|drops|lost|berakhir|pecah|terminates)\b", text_low):
        prefix = text_low[max(0, m.start() - 35) : m.start()]
        if not re.search(r"\b(?:not|n't|never|no|doesn't|does\s+not|won't|will\s+not|without|tidak|bukan)\b", prefix):
            return True
    return False


def render_deterministic_explanation(kbs_result: KBSResult) -> str:
    """Build a concise, deterministic, guaranteed-faithful explanation directly from the KBS proof trace."""
    lines = [f"VERDICT: {kbs_result.verdict}"]

    if kbs_result.missing_fields:
        fields_fmt = ", ".join(f.upper() for f in kbs_result.missing_fields)
        lines.append(f"Missing required data: {fields_fmt}.")

    for se in kbs_result.side_effects:
        if se.startswith("ends_concentration:"):
            spell = se.split(":", 1)[1].replace("_", " ").title()
            lines.append(f"Consequence: Concentration on {spell} ends immediately.")
        elif se.startswith("maintains_concentration:"):
            spell = se.split(":", 1)[1].replace("_", " ").title()
            lines.append(f"Consequence: Concentration on {spell} continues without breaking.")
        elif se == "speed_penalty_10ft":
            lines.append("Note: Below heavy armor Strength threshold reduces speed by 10 ft (penalty only, not illegal).")
        elif se == "has_higher_slot_for_upcasting_only":
            lines.append("Note: Higher-level multiclass spell slots can only be used for upcasting known/prepared spells.")
        elif se.startswith("max_attacks:") or se.startswith("min_guaranteed_attacks:") or se.startswith("max_possible_attacks:"):
            n = se.split(":", 1)[1]
            lines.append(f"Extra Attack limit: {n} attacks per Attack action (Extra Attack does not stack across classes).")

    if kbs_result.proof_trace:
        trace_summary = " | ".join(kbs_result.proof_trace)
        lines.append(f"Reasoning: {trace_summary}")

    if kbs_result.srd_citations:
        lines.append(f"Reference: {'; '.join(kbs_result.srd_citations)}")

    return "\n".join(lines)


def apply_guardrail(
    verbalized_text: str,
    num_tokens: int,
    hit_max_tokens: bool,
    kbs_result: KBSResult,
    max_tokens: int = MAX_VERBALIZATION_TOKENS,
) -> GuardrailOutcome:
    """Stage 4 symbolic guardrail per Proposal Section 5, with negation-aware verification."""
    reasons: List[str] = []

    loop_res = check_loop_details(verbalized_text, hit_max_tokens=hit_max_tokens)
    if loop_res.combined_loop:
        reasons.append(f"loop:{loop_res.reason}")

    if num_tokens > max_tokens:
        reasons.append(f"token_limit_exceeded:{num_tokens}>{max_tokens}")

    parsed_verdict = extract_verdict_from_text(verbalized_text)
    if parsed_verdict != kbs_result.verdict:
        reasons.append(f"verdict_mismatch:got={parsed_verdict},expected={kbs_result.verdict}")

    low = (verbalized_text or "").lower()

    if kbs_result.verdict == "INSUFFICIENT_DATA":
        for mf in kbs_result.missing_fields:
            mf_clean = mf.lower().replace("_", " ")
            if mf.lower() not in low and mf_clean not in low:
                reasons.append(f"missing_field_omitted:{mf}")

    for se in kbs_result.side_effects:
        if se.startswith("ends_concentration:"):
            spell = se.split(":", 1)[1].replace("_", " ")
            if not _has_affirmative_concentration_end(low, spell):
                reasons.append(f"side_effect_omitted_or_negated:{se}")
        elif se.startswith("maintains_concentration:"):
            spell = se.split(":", 1)[1].replace("_", " ")
            if spell not in low or _has_contradictory_concentration_end(low):
                reasons.append(f"side_effect_contradicted:{se}")

    if "srd" not in low and not any(c.lower() in low for c in kbs_result.srd_citations):
        reasons.append("missing_srd_citation")

    if reasons:
        fallback = render_deterministic_explanation(kbs_result)
        return GuardrailOutcome(
            accepted=False,
            final_text=fallback,
            used_fallback=True,
            loop_detected=loop_res.combined_loop,
            repetition_loop=loop_res.repetition_loop,
            hit_max_tokens=loop_res.hit_max_tokens,
            reasons=reasons,
        )

    return GuardrailOutcome(
        accepted=True,
        final_text=verbalized_text.strip(),
        used_fallback=False,
        loop_detected=False,
        repetition_loop=False,
        hit_max_tokens=False,
        reasons=[],
    )
