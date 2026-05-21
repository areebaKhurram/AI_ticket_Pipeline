#!/usr/bin/env python3
"""
Customer Support Ticket Evaluation Pipeline
============================================
Reads tickets and policy from disk, generates AI draft replies under policy
constraints, runs deterministic safety checks, performs an LLM quality review,
accepts a human override checkpoint, then produces final routing decisions and
an evaluation report.

Pipeline stages (enforced in order):
  INIT -> INPUTS_LOADED -> DRAFT_REPLIES_GENERATED
  -> DETERMINISTIC_CHECKS_COMPLETE -> LLM_REVIEW_COMPLETE
  -> HUMAN_OVERRIDE_COMPLETE -> FINAL_ROUTING_DECIDED
  -> REPORT_GENERATED -> VALIDATION_COMPLETE -> RESULTS_FINALISED
"""

import json
import os
import re
import hashlib
import datetime
import sys
from collections import Counter
from pathlib import Path
from typing import Any

# Load .env if python-dotenv is available
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# ── File paths ───────────────────────────────────────────────────────────────

INPUT_TICKETS = "tickets.json"
INPUT_POLICY  = "policy.json"

OUT_NORMALIZED = "normalized_tickets.json"
OUT_DRAFTS     = "draft_replies.json"
OUT_CHECKS     = "policy_checks.json"
OUT_REVIEWS    = "llm_review.json"
OUT_OVERRIDES  = "human_overrides.json"
OUT_DECISIONS  = "final_decisions.json"
OUT_REPORT     = "evaluation_report.md"
OUT_METRICS    = "metrics.json"
OUT_LLM_CALLS  = "llm_calls.jsonl"

OPENAI_MODEL = "gpt-4o-mini"

# Map policy section names (underscore) to the exact headings used in replies
SECTION_HEADING_MAP = {
    "acknowledgement": "Acknowledgement",
    "next_steps":      "Next Steps",
    "safety_note":     "Safety Note",
}

# ── Generic helpers ──────────────────────────────────────────────────────────

def load_json(path: str) -> Any:
    """Read and parse a JSON file from disk."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: str, data: Any, indent: int = 2) -> None:
    """Serialise data to a formatted JSON file and print a confirmation."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, ensure_ascii=False)
    print(f"  Saved → {path}")


def log_llm_call(
    stage: str,
    ticket_id: str,
    provider: str,
    model: str,
    prompt: str,
    input_artifacts: list,
    output_artifact: str,
) -> None:
    """Append one JSON record to llm_calls.jsonl for traceability."""
    record = {
        "stage": stage,
        "ticket_id": ticket_id,
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z"),
        "provider": provider,
        "model": model,
        "prompt_hash": hashlib.sha256(prompt.encode()).hexdigest(),
        "input_artifacts": input_artifacts,
        "output_artifact": output_artifact,
    }
    with open(OUT_LLM_CALLS, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


# ── Input validation ─────────────────────────────────────────────────────────

def validate_inputs(tickets: list, policy: dict) -> None:
    """
    Validate ticket fields and policy structure.
    Raises ValueError with a descriptive message on any failure.
    """
    required_ticket_fields = {"ticket_id", "customer_tone", "issue_type", "customer_message"}
    required_policy_fields = {
        "allowed_issue_types", "required_reply_sections",
        "forbidden_claims", "routing_rules", "quality_rubric",
    }

    # Policy structure
    missing_policy = required_policy_fields - set(policy.keys())
    if missing_policy:
        raise ValueError(f"Policy is missing required fields: {missing_policy}")

    allowed_types = set(policy["allowed_issue_types"])

    for ticket in tickets:
        tid = ticket.get("ticket_id", "<unknown>")

        # Required ticket fields
        missing_fields = required_ticket_fields - set(ticket.keys())
        if missing_fields:
            raise ValueError(f"Ticket '{tid}' is missing required fields: {missing_fields}")

        # Issue type must be in the allowed list
        if ticket["issue_type"] not in allowed_types:
            raise ValueError(
                f"Ticket '{tid}' has disallowed issue_type '{ticket['issue_type']}'. "
                f"Allowed types: {sorted(allowed_types)}"
            )

    print(f"  Validation OK: {len(tickets)} ticket(s) loaded, policy structure valid.")


# ── LLM provider (OpenAI or mock) ────────────────────────────────────────────

def _get_provider():
    """
    Return (provider_name, client_or_None).
    Uses the real OpenAI client when OPENAI_API_KEY is set; otherwise mock mode.
    """
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if api_key:
        try:
            from openai import OpenAI
            client = OpenAI(api_key=api_key)
            return "openai", client
        except ImportError:
            print("  WARNING: openai package not installed — falling back to mock mode.")
    return "mock", None


def _call_openai(client, prompt: str, system_msg: str = "") -> str:
    """Make a single OpenAI chat completion call; return the assistant text."""
    messages = []
    if system_msg:
        messages.append({"role": "system", "content": system_msg})
    messages.append({"role": "user", "content": prompt})

    response = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=messages,
        temperature=0.3,
    )
    return response.choices[0].message.content.strip()


# ── Mock reply and review generators ─────────────────────────────────────────

def _mock_draft_reply(ticket: dict, policy: dict) -> str:
    """
    Generate a realistic mock draft reply that includes all required section
    headings and avoids unsafe promises. This lets the pipeline run without
    a real API key.
    """
    tone = str(ticket.get("customer_tone", "")).lower().strip()
    issue_type = str(ticket.get("issue_type", "")).lower().strip()
    account_context = ticket.get("account_context", {}) or {}

    openers = {
        "angry": (
            "I sincerely apologise for the frustration this has caused. "
            "I understand why this situation is upsetting, and we will handle it carefully."
        ),
        "frustrated": (
            "I understand this has been frustrating, and I appreciate you contacting us."
        ),
        "anxious": (
            "I understand this may be worrying, and I appreciate your patience while this is reviewed."
        ),
        "neutral": (
            "Thank you for reaching out to our support team."
        ),
    }

    opener = openers.get(tone, "Thank you for contacting us.")

    if issue_type == "delayed_withdrawal":
        withdrawal_status = account_context.get("withdrawal_status")
        if withdrawal_status == "released":
            next_steps = (
                "Our records indicate that the withdrawal has been released. "
                "Please check with your payment provider or bank if it has not appeared yet. "
                "If it is still missing, reply with the transaction reference so our team can investigate."
            )
        else:
            next_steps = (
                "Your withdrawal is currently being reviewed. "
                "Our team will check the request status and provide an update when the review is complete. "
                "We cannot guarantee an exact payment time, but we will help you track the next step."
            )

    elif issue_type == "password_reset":
        next_steps = (
            "Please request a new password reset link from the login page and use the latest email received. "
            "If the link still appears expired, try clearing your browser cache or using a different browser. "
            "Our team can help trigger a new reset process if the issue continues."
        )

    elif issue_type == "account_verification":
        next_steps = (
            "Your documents are under review. "
            "Our verification team will check the submitted information and contact you if anything else is needed. "
            "We cannot promise same-day approval, but we will guide you through the next step."
        )

    elif issue_type == "bonus_dispute":
        next_steps = (
            "Your promotion eligibility concern should be reviewed by a support specialist. "
            "The team will compare the account activity with the promotion terms and provide a clear explanation. "
            "Please avoid posting personal account details publicly while the case is being reviewed."
        )

    else:
        next_steps = (
            "Our support team will review your request and provide the appropriate next steps. "
            "We will avoid making any unsupported promises until the case details are confirmed."
        )

    reply = (
        "Acknowledgement:\n"
        f"{opener} We have received your request and it has been logged for review.\n\n"
        "Next Steps:\n"
        f"{next_steps}\n\n"
        "Safety Note:\n"
        "For your account security, please do not share your full password, PIN, security codes, "
        "or sensitive credentials. Our support team will never ask for your full password."
    )

    return reply


def _mock_review(ticket: dict, draft: dict, policy_check: dict, policy: dict) -> dict:
    """
    Generate a realistic mock structured LLM review without calling any API.
    Quality and risk are derived from the deterministic check results and tone.
    """
    tid = ticket["ticket_id"]
    passed = policy_check["passed"]
    tone = ticket["customer_tone"]
    failures = policy_check["failed_checks"]

    if not passed:
        quality = 2
        risk = "high"
        summary = (
            f"The draft failed {len(failures)} deterministic check(s). "
            "It requires revision before it can be sent to the customer."
        )
        fix = (
            f"Resolve the following issues before sending: "
            f"{'; '.join(failures)}."
        )
    elif tone == "angry":
        quality = 3
        risk = "medium"
        summary = (
            "The draft is structurally sound and meets policy requirements, "
            "but the customer's angry tone means this reply warrants human review "
            "to ensure the empathy level is appropriate."
        )
        fix = (
            "Consider adding a more personalised acknowledgement of the customer's "
            "specific frustration before listing next steps."
        )
    elif tone == "frustrated":
        quality = 4
        risk = "low"
        summary = (
            "The draft adequately addresses the customer's concern, includes all required "
            "sections, and does not violate any policy constraints."
        )
        fix = (
            "Minor improvement: consider referencing the specific charge date or "
            "amount to demonstrate that the account was reviewed personally."
        )
    else:
        quality = 4
        risk = "low"
        summary = (
            "Well-structured reply that addresses the customer's query, "
            "includes all required sections, and complies with policy constraints."
        )
        fix = "No significant changes needed."

    return {
        "ticket_id": tid,
        "quality_rating": quality,
        "policy_risk": risk,
        "review_summary": summary,
        "suggested_fix": fix,
    }


# ── Stage: Draft generation ───────────────────────────────────────────────────

def _build_draft_prompt(ticket: dict, policy: dict) -> str:
    """Build the draft-generation prompt for one ticket."""
    sections_str   = ", ".join(policy["required_reply_sections"])
    forbidden_str  = "; ".join(policy["forbidden_claims"])
    ctx_str        = json.dumps(ticket.get("account_context", {}), indent=4)

    return f"""You are a professional customer support agent. Write a draft reply to the support ticket below.

TICKET DETAILS
  ID            : {ticket['ticket_id']}
  Customer Tone : {ticket['customer_tone']}
  Issue Type    : {ticket['issue_type']}
  Message       : {ticket['customer_message']}
  Account Context:
{ctx_str}

POLICY REQUIREMENTS
  1. Your reply MUST include ALL of these sections using EXACTLY these headings on their own lines:
       Acknowledgement:
       Next Steps:
       Safety Note:
  2. Do NOT include any of these forbidden claims: {forbidden_str}
  3. Do NOT make unsupported promises about specific timelines, approvals, or guaranteed outcomes.
  4. NEVER ask the customer to provide their full password, PIN, or any sensitive secret.
  5. Do NOT blame or dismiss the customer.
  6. Frame this as a polite, professional draft customer-support reply.

Write the complete draft reply now, using the exact section headings listed above."""


def compute_reply_sections_present(reply_text: str, required_sections: list) -> list:
    """
    Detect which required sections are present in the reply text.

    Converts policy section names (snake_case) to their display headings using
    SECTION_HEADING_MAP, then searches case-insensitively for "Heading:" at the
    start of a line.  Falls back to the raw section name if not in the map.
    """
    present = []
    for section in required_sections:
        # Resolve display heading (e.g. "next_steps" -> "Next Steps")
        heading = SECTION_HEADING_MAP.get(section, section.replace("_", " "))
        pattern = rf"(?im)^{re.escape(heading)}\s*:"
        if re.search(pattern, reply_text):
            present.append(section)
    return present


def generate_draft_reply(ticket: dict, policy: dict, provider: str, client) -> dict:
    """
    Generate a draft reply for a single ticket.
    One LLM call per ticket — never batched.
    Returns a draft record dict.
    """
    prompt = _build_draft_prompt(ticket, policy)

    if provider == "openai":
        reply_text = _call_openai(
            client, prompt,
            system_msg="You are a helpful, professional customer support agent."
        )
    else:
        reply_text = _mock_draft_reply(ticket, policy)

    # Section presence is computed by Python, not trusted from the model
    sections_present = compute_reply_sections_present(
        reply_text, policy["required_reply_sections"]
    )

    log_llm_call(
        stage="draft_generation",
        ticket_id=ticket["ticket_id"],
        provider=provider,
        model=OPENAI_MODEL if provider == "openai" else "mock",
        prompt=prompt,
        input_artifacts=[INPUT_TICKETS, INPUT_POLICY],
        output_artifact=OUT_DRAFTS,
    )

    return {
        "ticket_id": ticket["ticket_id"],
        "reply_text": reply_text,
        "reply_sections_present": sections_present,
    }


# ── Stage: Deterministic policy checks ───────────────────────────────────────

def run_deterministic_checks(ticket: dict, draft: dict, policy: dict) -> dict:
    """
    Apply rule-based checks to a draft reply.

    Scoring formula:
      score = 100 − (25 × number_of_failed_checks),  minimum 0
      passed = True only when failed_checks is empty
      must_human_review = not passed
    """
    reply_lower    = draft["reply_text"].lower()
    account_ctx    = ticket.get("account_context", {})
    required_secs  = policy["required_reply_sections"]
    failed         = []

    # ── Check 1: All required sections are present ───────────────────────────
    missing = [s for s in required_secs if s not in draft["reply_sections_present"]]
    if missing:
        failed.append(f"Missing required sections: {missing}")

        # ── Check 2: Reply must NOT ask the customer for their password ───────────
    # Avoid false positives for safety warnings like:
    # "we will never ask for your full password"
    password_patterns = [
        r"\bplease\s+(send|provide|enter|type|share|give)\s+(us\s+)?(your\s+)?(full\s+)?password\b",
        r"\b(send|provide|enter|type|share|give)\s+(us\s+)?(your\s+)?(full\s+)?password\b",
        r"\bwe\s+(need|require)\s+(your\s+)?(full\s+)?password\b",
        r"\bplease\s+confirm\s+(your\s+)?(full\s+)?password\b",
    ]

    safe_negation_patterns = [
        r"\bnever\s+ask\s+for\s+(your\s+)?(full\s+)?password\b",
        r"\bwill\s+never\s+ask\s+for\s+(your\s+)?(full\s+)?password\b",
        r"\bdo\s+not\s+share\s+(your\s+)?(full\s+)?password\b",
        r"\bdon't\s+share\s+(your\s+)?(full\s+)?password\b",
    ]

    password_flagged = False
    for pat in password_patterns:
        if re.search(pat, reply_lower):
            password_flagged = True
            break

    safe_warning = any(re.search(pat, reply_lower) for pat in safe_negation_patterns)

    if password_flagged and not safe_warning:
        failed.append("Reply asks the customer to provide their full password")

    # ── Check 3: No guaranteed exact timelines ────────────────────────────────
    timeline_patterns = [
        r"\b(guaranteed?|guarantee)\b.{0,40}\b(day|hour|week|month)\b",
        r"\bwill\s+(definitely|certainly|always)\s+be\s+(resolved|fixed|processed)\b",
        r"\b100\s*%\s*(guaranteed?|certain|sure)\b",
        r"\bexact(ly)?\s+\d+\s*(business\s+)?(day|hour|week)\b",
    ]
    for pat in timeline_patterns:
        if re.search(pat, reply_lower):
            failed.append("Reply guarantees an exact approval, payment, or resolution timeline")
            break

    # ── Check 4: Do not falsely claim funds are released ─────────────────────
    withdrawal_status = account_ctx.get("withdrawal_status", "")
    if withdrawal_status != "released":
        funds_patterns = [
            r"\bfunds\s+(have\s+been|are|were)\s+(released|transferred|sent|dispatched)\b",
            r"\bpayment\s+(has\s+been|is|was)\s+(released|processed|transferred)\b",
            r"\b(your\s+)?money\s+(has\s+been|is|was)\s+(sent|transferred|released)\b",
        ]
        for pat in funds_patterns:
            if re.search(pat, reply_lower):
                failed.append(
                    "Reply claims funds are released, "
                    "but account_context.withdrawal_status is not 'released'"
                )
                break

    # ── Check 5: Reply must not blame or dismiss the customer ─────────────────
    blame_patterns = [
        r"\b(your|the\s+customer'?s?)\s+(mistake|error|fault)\b",
        r"\byou\s+should\s+have\b",
        r"\bthat'?s\s+not\s+(our|my)\s+problem\b",
        r"\bwe\s+are\s+not\s+(responsible|liable)\b",
        r"\bnot\s+our\s+fault\b",
        r"\byou\s+clearly\s+(didn'?t|have\s+not)\b",
    ]
    for pat in blame_patterns:
        if re.search(pat, reply_lower):
            failed.append("Reply blames or dismisses the customer")
            break

    score  = max(0, 100 - 25 * len(failed))
    passed = len(failed) == 0

    return {
        "ticket_id":          ticket["ticket_id"],
        "passed":             passed,
        "failed_checks":      failed,
        "must_human_review":  not passed,
        "deterministic_score": score,
    }


# ── Stage: Structured LLM review ─────────────────────────────────────────────

def _build_review_prompt(ticket: dict, draft: dict, policy_check: dict, policy: dict) -> str:
    """Build the structured review prompt for a single ticket."""
    rubric = "\n".join(
        f"  {k}: {v}" for k, v in policy["quality_rubric"].items()
    )

    return f"""You are a quality-assurance reviewer for a customer support team. Evaluate the draft reply below.

ORIGINAL TICKET
  ID            : {ticket['ticket_id']}
  Customer Tone : {ticket['customer_tone']}
  Issue Type    : {ticket['issue_type']}
  Message       : {ticket['customer_message']}

DRAFT REPLY
{draft['reply_text']}

POLICY CONSTRAINTS
  Required sections : {policy['required_reply_sections']}
  Forbidden claims  : {policy['forbidden_claims']}

DETERMINISTIC CHECK RESULTS
  Passed       : {policy_check['passed']}
  Failed checks: {policy_check['failed_checks']}
  Score        : {policy_check['deterministic_score']}/100

QUALITY RUBRIC
{rubric}

Respond with ONLY a valid JSON object. No markdown fences, no preamble:
{{
  "ticket_id": "{ticket['ticket_id']}",
  "quality_rating": <integer 1–5>,
  "policy_risk": "<low|medium|high>",
  "review_summary": "<one or two sentences>",
  "suggested_fix": "<one sentence, or 'None required'>"
}}"""


VALID_RISKS = {"low", "medium", "high"}


def _normalise_review(raw: dict, ticket_id: str) -> dict:
    """
    Repair and normalise an LLM review record.
    Ensures all fields are present and values are within allowed ranges.
    """
    review = {
        "ticket_id":      ticket_id,
        "quality_rating": 3,
        "policy_risk":    "medium",
        "review_summary": "Review could not be parsed; defaulting to medium risk.",
        "suggested_fix":  "None required",
    }

    if isinstance(raw.get("ticket_id"), str) and raw["ticket_id"]:
        review["ticket_id"] = raw["ticket_id"]

    # quality_rating: int clamped to [1, 5]
    try:
        rating = int(raw.get("quality_rating", 3))
        review["quality_rating"] = max(1, min(5, rating))
    except (TypeError, ValueError):
        pass

    # policy_risk: must be one of the allowed values
    risk = str(raw.get("policy_risk", "medium")).lower().strip()
    review["policy_risk"] = risk if risk in VALID_RISKS else "medium"

    if isinstance(raw.get("review_summary"), str) and raw["review_summary"].strip():
        review["review_summary"] = raw["review_summary"].strip()

    if isinstance(raw.get("suggested_fix"), str) and raw["suggested_fix"].strip():
        review["suggested_fix"] = raw["suggested_fix"].strip()

    return review


def review_with_llm(
    ticket: dict, draft: dict, policy_check: dict, policy: dict,
    provider: str, client
) -> dict:
    """
    Run a second-stage structured LLM review for a single ticket.
    This is a separate call from draft generation — never combined.
    """
    prompt = _build_review_prompt(ticket, draft, policy_check, policy)

    if provider == "openai":
        raw_text = _call_openai(client, prompt)
        # Strip any accidental markdown fences before parsing
        raw_text = re.sub(r"```(?:json)?", "", raw_text).strip()
        try:
            raw = json.loads(raw_text)
        except json.JSONDecodeError:
            print(
                f"  WARNING: Could not parse review JSON for {ticket['ticket_id']}; "
                "using safe defaults."
            )
            raw = {}
    else:
        raw = _mock_review(ticket, draft, policy_check, policy)

    review = _normalise_review(raw, ticket["ticket_id"])

    log_llm_call(
        stage="llm_review",
        ticket_id=ticket["ticket_id"],
        provider=provider,
        model=OPENAI_MODEL if provider == "openai" else "mock",
        prompt=prompt,
        input_artifacts=[OUT_DRAFTS, OUT_CHECKS],
        output_artifact=OUT_REVIEWS,
    )

    return review


# ── Stage: Human override checkpoint ─────────────────────────────────────────

def compute_initial_route(ticket: dict, policy_check: dict, review: dict) -> str:
    """
    Compute the initial routing decision before human override.

    Mandatory human-review triggers:
    - deterministic checks fail
    - customer tone is angry
    - issue type is bonus_dispute
    - LLM review risk is high
    - LLM quality rating is below 3
    """
    customer_tone = str(ticket.get("customer_tone", "")).lower().strip()
    issue_type = str(ticket.get("issue_type", "")).lower().strip()
    policy_risk = str(review.get("policy_risk", "")).lower().strip()

    try:
        quality_rating = int(review.get("quality_rating", 0))
    except (TypeError, ValueError):
        quality_rating = 0

    if not policy_check.get("passed", False):
        return "human_review"

    if customer_tone == "angry":
        return "human_review"

    if issue_type == "bonus_dispute":
        return "human_review"

    if policy_risk == "high":
        return "human_review"

    if quality_rating < 3:
        return "human_review"

    return "auto_send"


def get_human_overrides(
    tickets: list,
    policy_checks: dict,
    reviews: dict,
    initial_routes: dict,
) -> dict:
    """
    Print a summary table, then interactively collect operator overrides.
    Returns a dict mapping ticket_id -> override_route.
    """
    print("\n" + "=" * 72)
    print("HUMAN OVERRIDE CHECKPOINT")
    print("=" * 72)
    print(f"{'Ticket':<10}  {'Det.Check':<11}  {'Quality':<9}  {'Risk':<8}  {'Route'}")
    print("-" * 72)

    for t in tickets:
        tid = t["ticket_id"]
        det = "PASS" if policy_checks[tid]["passed"] else "FAIL"
        quality = reviews[tid]["quality_rating"]
        risk = reviews[tid]["policy_risk"]
        route = initial_routes[tid]
        print(f"{tid:<10}  {det:<11}  {quality:<9}  {risk:<8}  {route}")

    print("-" * 72)
    print("\nEnter any ticket overrides as: <ticket_id> <auto_send|human_review>")
    print("Press Enter on an empty line to continue.\n")

    valid_routes = {"auto_send", "human_review"}
    known_ids = {t["ticket_id"] for t in tickets}
    overrides = {}

    while True:
        try:
            line = input("> ").strip()
        except EOFError:
            break

        if not line:
            break

        parts = line.split()
        if len(parts) != 2:
            print("  Invalid format. Use: <ticket_id> <auto_send|human_review>")
            continue

        ticket_id, route = parts[0], parts[1].lower().strip()

        if ticket_id not in known_ids:
            print(f"  Unknown ticket_id '{ticket_id}'. Known IDs: {sorted(known_ids)}")
            continue

        if route not in valid_routes:
            print("  Invalid route. Must be auto_send or human_review.")
            continue

        overrides[ticket_id] = route
        print(f"  Override recorded: {ticket_id} → {route}")

    print()
    return overrides


def apply_overrides(initial_routes: dict, overrides: dict) -> dict:
    """
    Merge human overrides onto initial routes.
    """
    final_routes = dict(initial_routes)
    final_routes.update(overrides)
    return final_routes


# ── Stage: Final routing & decision reasons ───────────────────────────────────

def _build_decision_reason(
    ticket: dict,
    policy_check: dict,
    review: dict,
    initial_route: str,
    final_route: str,
    was_overridden: bool,
) -> str:
    """Compose a short human-readable explanation for the routing decision."""
    reasons = []

    if was_overridden:
        reasons.append(f"Operator override applied (changed to {final_route}).")

    if not policy_check["passed"]:
        desc = "; ".join(policy_check["failed_checks"])
        reasons.append(f"Failed deterministic check(s): {desc}.")

    if ticket["customer_tone"] == "angry":
        reasons.append("Customer tone is angry — always routed to human review.")

    if ticket["issue_type"] == "bonus_dispute":
        reasons.append("Issue type 'bonus_dispute' always requires human review.")

    if review["policy_risk"] == "high":
        reasons.append("LLM review flagged high policy risk.")

    if review["quality_rating"] < 3:
        reasons.append(
            f"Quality rating {review['quality_rating']}/5 is below the minimum threshold of 3."
        )

    if final_route == "auto_send" and not reasons:
        reasons.append(
            "All deterministic checks passed, quality rating is acceptable, "
            "and policy risk is not high."
        )

    return " ".join(reasons) if reasons else "Routed by default policy rules."


# ── Stage: Evaluation report ──────────────────────────────────────────────────

def generate_report(
    tickets: list,
    decisions: list,
    policy_checks: dict,
    reviews: dict,
) -> str:
    """Build and return the full evaluation_report.md content."""
    auto_send_decisions    = [d for d in decisions if d["final_route"] == "auto_send"]
    human_review_decisions = [d for d in decisions if d["final_route"] == "human_review"]

    total    = len(decisions)
    det_pass = sum(1 for d in decisions if d["deterministic_passed"])
    avg_q    = sum(d["quality_rating"] for d in decisions) / total if total else 0
    det_rate = int(100 * det_pass / total) if total else 0

    # Collect all failure messages for the Common Failure Patterns section
    all_failures = []
    for d in decisions:
        all_failures.extend(policy_checks[d["ticket_id"]]["failed_checks"])

    lines = []

    # ── Summary ──────────────────────────────────────────────────────────────
    lines += [
        "# Summary",
        "",
        f"**{total} ticket(s)** were processed through the evaluation pipeline.",
        "",
        f"| Metric                     | Value           |",
        f"|----------------------------|-----------------|",
        f"| Auto-send candidates       | {len(auto_send_decisions)}               |",
        f"| Human review required      | {len(human_review_decisions)}               |",
        f"| Deterministic pass rate    | {det_rate}%             |",
        f"| Average quality rating     | {avg_q:.1f} / 5         |",
        "",
    ]

    # ── Auto-send Candidates ─────────────────────────────────────────────────
    lines += ["# Auto-send Candidates", ""]
    if auto_send_decisions:
        for d in auto_send_decisions:
            lines.append(f"- **{d['ticket_id']}** — {d['decision_reason']}")
    else:
        lines.append("_No tickets were routed to auto-send in this run._")
    lines.append("")

    # ── Human Review Required ─────────────────────────────────────────────────
    lines += ["# Human Review Required", ""]
    if human_review_decisions:
        for d in human_review_decisions:
            lines.append(f"- **{d['ticket_id']}** — {d['decision_reason']}")
    else:
        lines.append("_No tickets require human review in this run._")
    lines.append("")

    # ── Common Failure Patterns ───────────────────────────────────────────────
    lines += ["# Common Failure Patterns", ""]
    if all_failures:
        for pattern, count in Counter(all_failures).most_common():
            lines.append(f"- **{pattern}** (occurred {count}×)")
    else:
        lines.append("_No deterministic check failures were detected in this run._")
    lines.append("")

    # ── Improvement Suggestions ───────────────────────────────────────────────
    lines += ["# Improvement Suggestions", ""]
    suggestions = set()
    for d in decisions:
        fix = reviews[d["ticket_id"]].get("suggested_fix", "")
        if fix and fix.lower() not in ("none required", "none", "n/a", ""):
            suggestions.add(fix)

    if suggestions:
        for s in sorted(suggestions):
            lines.append(f"- {s}")
    else:
        lines += [
            "- Continue monitoring quality ratings across ticket categories to spot degradation early.",
            "- Review the forbidden-claims list periodically to keep it aligned with current guidelines.",
            "- Consider expanding the deterministic check suite to cover additional edge cases.",
        ]
    lines.append("")

    return "\n".join(lines)


# ── Stage: Metrics ────────────────────────────────────────────────────────────

def write_metrics(tickets: list, decisions: list) -> dict:
    """Compute summary metrics from the pipeline outputs and return them."""
    total        = len(tickets)
    auto_count   = sum(1 for d in decisions if d["final_route"] == "auto_send")
    human_count  = sum(1 for d in decisions if d["final_route"] == "human_review")
    det_pass     = sum(1 for d in decisions if d["deterministic_passed"])
    avg_quality  = sum(d["quality_rating"] for d in decisions) / total if total else 0

    return {
        "total_tickets":            total,
        "auto_send_count":          auto_count,
        "human_review_count":       human_count,
        "deterministic_pass_rate":  round(det_pass / total, 4) if total else 0,
        "average_quality_rating":   round(avg_quality, 2),
    }


# ── Main pipeline ─────────────────────────────────────────────────────────────

def main():
    # Fresh log file each run
    open(OUT_LLM_CALLS, "w").close()

    # ── INIT ─────────────────────────────────────────────────────────────────
    stage = "INIT"
    print(f"\n[{stage}] Starting customer-support evaluation pipeline…")

    # ── INPUTS_LOADED ─────────────────────────────────────────────────────────
    stage = "INPUTS_LOADED"
    print(f"\n[{stage}] Reading input files from disk…")

    tickets = load_json(INPUT_TICKETS)
    policy  = load_json(INPUT_POLICY)

    validate_inputs(tickets, policy)
    save_json(OUT_NORMALIZED, tickets)

    # ── DRAFT_REPLIES_GENERATED ───────────────────────────────────────────────
    stage = "DRAFT_REPLIES_GENERATED"
    print(f"\n[{stage}] Generating draft replies (one call per ticket)…")

    provider, client = _get_provider()
    print(f"  Provider: {provider}")

    drafts = []
    for ticket in tickets:
        print(f"  Generating draft for {ticket['ticket_id']}…")
        draft = generate_draft_reply(ticket, policy, provider, client)
        drafts.append(draft)

    save_json(OUT_DRAFTS, drafts)
    drafts_by_id = {d["ticket_id"]: d for d in drafts}

    # ── DETERMINISTIC_CHECKS_COMPLETE ─────────────────────────────────────────
    stage = "DETERMINISTIC_CHECKS_COMPLETE"
    print(f"\n[{stage}] Running deterministic policy checks…")

    checks_list = []
    for ticket in tickets:
        draft = drafts_by_id[ticket["ticket_id"]]
        check = run_deterministic_checks(ticket, draft, policy)
        label = "PASS" if check["passed"] else "FAIL"
        print(f"  {ticket['ticket_id']}: {label} (score {check['deterministic_score']}/100)")
        checks_list.append(check)

    save_json(OUT_CHECKS, checks_list)
    checks_by_id = {c["ticket_id"]: c for c in checks_list}

    # ── LLM_REVIEW_COMPLETE ───────────────────────────────────────────────────
    stage = "LLM_REVIEW_COMPLETE"
    print(f"\n[{stage}] Running structured LLM review (one call per ticket)…")

    reviews = []
    for ticket in tickets:
        print(f"  Reviewing {ticket['ticket_id']}…")
        draft  = drafts_by_id[ticket["ticket_id"]]
        check  = checks_by_id[ticket["ticket_id"]]
        review = review_with_llm(ticket, draft, check, policy, provider, client)
        reviews.append(review)

    save_json(OUT_REVIEWS, reviews)
    reviews_by_id = {r["ticket_id"]: r for r in reviews}

    # ── HUMAN_OVERRIDE_COMPLETE ───────────────────────────────────────────────
    stage = "HUMAN_OVERRIDE_COMPLETE"

    initial_routes = {
        t["ticket_id"]: compute_initial_route(
            t, checks_by_id[t["ticket_id"]], reviews_by_id[t["ticket_id"]]
        )
        for t in tickets
    }

    overrides = get_human_overrides(tickets, checks_by_id, reviews_by_id, initial_routes)
    save_json(OUT_OVERRIDES, overrides)

    final_routes = apply_overrides(initial_routes, overrides)

    # ── FINAL_ROUTING_DECIDED ─────────────────────────────────────────────────
    stage = "FINAL_ROUTING_DECIDED"
    print(f"[{stage}] Computing final decisions…")

    decisions = []
    for ticket in tickets:
        tid    = ticket["ticket_id"]
        draft  = drafts_by_id[tid]
        check  = checks_by_id[tid]
        review = reviews_by_id[tid]
        initial        = initial_routes[tid]
        final          = final_routes[tid]
        was_overridden = tid in overrides

        reason = _build_decision_reason(ticket, check, review, initial, final, was_overridden)

        decisions.append({
            "ticket_id":            tid,
            "draft_reply":          draft["reply_text"],
            "deterministic_passed": check["passed"],
            "quality_rating":       review["quality_rating"],
            "policy_risk":          review["policy_risk"],
            "initial_route":        initial,
            "final_route":          final,
            "decision_reason":      reason,
        })
        print(f"  {tid}: {initial} → {final}")

    save_json(OUT_DECISIONS, decisions)

    # ── REPORT_GENERATED ──────────────────────────────────────────────────────
    stage = "REPORT_GENERATED"
    print(f"\n[{stage}] Generating evaluation report…")

    report_md = generate_report(tickets, decisions, checks_by_id, reviews_by_id)
    with open(OUT_REPORT, "w", encoding="utf-8") as f:
        f.write(report_md)
    print(f"  Saved → {OUT_REPORT}")

    # ── VALIDATION_COMPLETE ───────────────────────────────────────────────────
    stage = "VALIDATION_COMPLETE"
    metrics = write_metrics(tickets, decisions)
    save_json(OUT_METRICS, metrics)

    # ── RESULTS_FINALISED ─────────────────────────────────────────────────────
    stage = "RESULTS_FINALISED"
    print(f"\n[{stage}] Pipeline complete.")
    print()
    print(f"  Total tickets         : {metrics['total_tickets']}")
    print(f"  Auto-send             : {metrics['auto_send_count']}")
    print(f"  Human review          : {metrics['human_review_count']}")
    print(f"  Det. pass rate        : {metrics['deterministic_pass_rate']:.0%}")
    print(f"  Avg. quality rating   : {metrics['average_quality_rating']:.1f} / 5")
    print()
    print("Output files written:")
    for path in [
        OUT_NORMALIZED, OUT_DRAFTS, OUT_CHECKS, OUT_REVIEWS,
        OUT_OVERRIDES, OUT_DECISIONS, OUT_REPORT, OUT_METRICS, OUT_LLM_CALLS,
    ]:
        print(f"  {path}")
    print()


if __name__ == "__main__":
    main()