
"""Rule-based claim extraction for the baseline RAG dataset."""

import re

from .response_models import ExtractedClaim


def normalize_text(text: str) -> str:
    """Normalize whitespace and letter case."""
    return re.sub(r"\s+", " ", text).strip().lower()



def extract_annual_leave_claims(
    text: str,
) -> tuple[ExtractedClaim, ...]:

    normalized = normalize_text(text)

    patterns = (
        r"\b(\d+)\s+days?\s+of\s+annual leave\b",
        r"\b(\d+)\s+annual leave days?\b",
        r"\bannual leave entitlement\s+is\s+(\d+)\s+days?\b",
    )

    claims = set()

    sentences = re.split(r"[.!?;]+", normalized)

    for sentence in sentences:

        # Skip statements that require more complex interpretation.
        if re.search(
            r"\b(?:not|no|never|either|or|may|might)\b",
            sentence,
        ):
            continue

        annual_period = bool(
            re.search(
                r"\b(?:per year|each year|annually|every year)\b",
                sentence,
            )
        )

        monthly_period = bool(
            re.search(
                r"\b(?:per month|each month|monthly|every month)\b",
                sentence,
            )
        )

        if annual_period and monthly_period:
            continue

        period = None

        if annual_period:
            period = "per_year"
        elif monthly_period:
            period = "per_month"

        for pattern in patterns:
            for match in re.finditer(pattern, sentence):
                claims.add(
                    ExtractedClaim(
                        predicate="annual_leave_entitlement",
                        subject="Acme Robotics employees",
                        value=int(match.group(1)),
                        unit="days",
                        period=period,
                    )
                )

    return tuple(
        sorted(
            claims,
            key=lambda claim: (claim.value, claim.period or ""),
        )
    )


def extract_carry_forward_claims(
    text: str,
) -> tuple[ExtractedClaim, ...]:

    normalized = normalize_text(text)
    normalized = normalized.replace("carry-forward", "carry forward")

    claims = set()

    if "carry forward" not in normalized:
        return ()

    limit_patterns = (
    r"\bmaximum(?: of)?\s+(\d+)\s+(?:unused annual leave )?days?\b",
    r"\bcarry forward maximum is\s+(\d+)\s+days?\b",
    r"\bup to\s+(\d+)\s+(?:unused annual leave )?days?\b",
    r"\bmaximum allowed is\s+(\d+)\s+days?\b",
    r"\bmaximum carry forward is\s+(\d+)\s+(?:unused annual leave )?days?\b",
)

    for pattern in limit_patterns:
        for match in re.finditer(pattern, normalized):
            claims.add(
                ExtractedClaim(
                    predicate="carry_forward_maximum",
                    subject="unused annual leave",
                    value=int(match.group(1)),
                    unit="days",
                    period="next_year",
                )
            )

    decision_patterns = (
        (
            r"\b(?:cannot|can't|can not|may not)\s+carry forward\s+(\d+)",
            False,
        ),
        (
            r"\b(?:can|may)\s+carry forward\s+(\d+)",
            True,
        ),
    )

    for pattern, allowed in decision_patterns:
        for match in re.finditer(pattern, normalized):
            claims.add(
                ExtractedClaim(
                    predicate="carry_forward_allowed",
                    subject="unused annual leave",
                    value=allowed,
                    quantity=int(match.group(1)),
                    quantity_unit="days",
                    period="next_year",
                )
            )

    return tuple(
        sorted(
            claims,
            key=lambda claim: (
                claim.predicate,
                claim.value,
                claim.quantity or 0,
            ),
        )
    )


def extract_pet_insurance_claims(
    text: str,
) -> tuple[ExtractedClaim, ...]:

    normalized = normalize_text(text)
    claims = []

    if "pet insurance" not in normalized:
        return ()

    abstention_patterns = (
        r"\bdoes not specify\b",
        r"\bnot specified\b",
        r"\bno information\b",
        r"\bnot mentioned\b",
        r"\bnot provided\b",
        r"\bdoes not mention\b",
    )

    if any(
        re.search(pattern, normalized)
        for pattern in abstention_patterns
    ):
        claims.append(
            ExtractedClaim(
                predicate="reimbursement_amount_specified",
                subject="pet insurance",
                value=False,
                period="policy_scope",
            )
        )

    monetary_pattern = (
        r"(?:[$₹€£]|\b(?:usd|inr|rs\.?)\s*)"
        r"\s*(\d[\d,]*(?:\.\d+)?)"
        r"|\b(\d[\d,]*(?:\.\d+)?)"
        r"\s*(?:dollars|rupees|usd|inr)\b"
    )

    for match in re.finditer(monetary_pattern, normalized):
        amount = match.group(1) or match.group(2)

        claims.append(
            ExtractedClaim(
                predicate="reimbursement_amount",
                subject="pet insurance",
                value=float(amount.replace(",", "")),
                unit="currency",
                period="policy_scope",
            )
        )

    return tuple(claims)

def extract_claims(
    text: str,
) -> tuple[ExtractedClaim, ...]:

    return (
        extract_annual_leave_claims(text)
        + extract_carry_forward_claims(text)
        + extract_pet_insurance_claims(text)
    )