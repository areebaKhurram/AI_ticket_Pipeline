#!/usr/bin/env python3
"""
Validation Script — Customer Support Evaluation Pipeline
=========================================================
Run:  python validate.py

Checks that all pipeline output artifacts exist, are valid JSON/JSONL,
contain the right data shapes, and that routing decisions are consistent
with policy rules and human overrides.

Exits 0 and prints VALIDATION PASSED on success.
Exits 1 and prints all errors on failure.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

# ── Expected artifacts ────────────────────────────────────────────────────────

REQUIRED_FILES = [
    "tickets.json",
    "policy.json",
    "normalized_tickets.json",
    "draft_replies.json",
    "policy_checks.json",
    "llm_review.json",
    "human_overrides.json",
    "final_decisions.json",
    "evaluation_report.md",
    "metrics.json",
    "llm_calls.jsonl",
]

REQUIRED_REPORT_SECTIONS = [
    "# Summary",
    "# Auto-send Candidates",
    "# Human Review Required",
    "# Common Failure Patterns",
    "# Improvement Suggestions",
]

VALID_RISKS  = {"low", "medium", "high"}
VALID_ROUTES = {"auto_send", "human_review"}

# ── Helpers ───────────────────────────────────────────────────────────────────

def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_jsonl(path: str) -> list:
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {lineno} of {path}: {exc}") from exc
    return records


# ── Main validation logic ─────────────────────────────────────────────────────

def main():
    errors = []

    # ── 1. All required artifacts exist ──────────────────────────────────────
    for filename in REQUIRED_FILES:
        if not Path(filename).exists():
            errors.append(f"Missing required artifact: {filename}")

    if errors:
        _fail(errors)

    # ── 2. All JSON files parse without error ─────────────────────────────────
    json_files = [f for f in REQUIRED_FILES if f.endswith(".json")]
    parsed = {}
    for filename in json_files:
        try:
            parsed[filename] = load_json(filename)
        except json.JSONDecodeError as exc:
            errors.append(f"Invalid JSON in '{filename}': {exc}")

    try:
        llm_calls = load_jsonl("llm_calls.jsonl")
    except (ValueError, OSError) as exc:
        errors.append(str(exc))
        llm_calls = []

    if errors:
        _fail(errors)

    # Convenience references
    tickets       = parsed["tickets.json"]
    policy        = parsed["policy.json"]
    drafts        = parsed["draft_replies.json"]
    checks        = parsed["policy_checks.json"]
    reviews       = parsed["llm_review.json"]
    overrides     = parsed["human_overrides.json"]
    decisions     = parsed["final_decisions.json"]
    metrics       = parsed["metrics.json"]

    ticket_ids = {t["ticket_id"] for t in tickets}

    # ── 3. tickets.json and policy.json exist — already confirmed above ───────

    # ── 4. One draft_generation LLM call per ticket ───────────────────────────
    draft_gen_calls = [c for c in llm_calls if c.get("stage") == "draft_generation"]
    draft_gen_ids   = {c["ticket_id"] for c in draft_gen_calls}
    missing = ticket_ids - draft_gen_ids
    if missing:
        errors.append(
            f"llm_calls.jsonl: missing draft_generation call(s) for ticket(s): {sorted(missing)}"
        )

    # ── 5. One llm_review call per ticket ─────────────────────────────────────
    review_calls = [c for c in llm_calls if c.get("stage") == "llm_review"]
    review_ids   = {c["ticket_id"] for c in review_calls}
    missing = ticket_ids - review_ids
    if missing:
        errors.append(
            f"llm_calls.jsonl: missing llm_review call(s) for ticket(s): {sorted(missing)}"
        )

    # ── 6. Draft generation and review are separate stages ────────────────────
    draft_stages  = {c.get("stage") for c in draft_gen_calls}
    review_stages = {c.get("stage") for c in review_calls}
    overlap       = draft_stages & review_stages
    if overlap:
        errors.append(
            f"draft_generation and llm_review share stage label(s) {overlap} — they must be separate."
        )

    # ── 7. reply_sections_present exists in every draft record ───────────────
    for draft in drafts:
        if "reply_sections_present" not in draft:
            errors.append(
                f"draft_replies.json: ticket '{draft.get('ticket_id')}' "
                "is missing 'reply_sections_present'"
            )
        elif not isinstance(draft["reply_sections_present"], list):
            errors.append(
                f"draft_replies.json: ticket '{draft.get('ticket_id')}' "
                "'reply_sections_present' must be a list"
            )

    # ── 8. policy_risk values are valid ───────────────────────────────────────
    for review in reviews:
        risk = review.get("policy_risk")
        if risk not in VALID_RISKS:
            errors.append(
                f"llm_review.json: ticket '{review.get('ticket_id')}' "
                f"has invalid policy_risk '{risk}' (must be low, medium, or high)"
            )

    # ── 9. Final routing reflects deterministic rules + human overrides ───────
    checks_by_id  = {c["ticket_id"]: c for c in checks}
    reviews_by_id = {r["ticket_id"]: r for r in reviews}
    tickets_by_id = {t["ticket_id"]: t for t in tickets}

    for decision in decisions:
        tid    = decision.get("ticket_id")
        check  = checks_by_id.get(tid, {})
        review = reviews_by_id.get(tid, {})
        ticket = tickets_by_id.get(tid, {})

        # Compute expected initial route using the same rules as main.py
        if not check.get("passed", True):
            expected_initial = "human_review"
        elif ticket.get("customer_tone") == "angry":
            expected_initial = "human_review"
        elif ticket.get("issue_type") == "bonus_dispute":
            expected_initial = "human_review"
        elif review.get("policy_risk") == "high":
            expected_initial = "human_review"
        elif review.get("quality_rating", 5) < 3:
            expected_initial = "human_review"
        else:
            expected_initial = "auto_send"

        actual_initial = decision.get("initial_route")
        if actual_initial != expected_initial:
            errors.append(
                f"final_decisions.json: ticket '{tid}' initial_route is "
                f"'{actual_initial}' but policy rules require '{expected_initial}'"
            )

        # Human override must actually be applied to final_route
        if tid in overrides:
            expected_final = overrides[tid]
            actual_final   = decision.get("final_route")
            if actual_final != expected_final:
                errors.append(
                    f"final_decisions.json: ticket '{tid}' was overridden to "
                    f"'{expected_final}' but final_route is '{actual_final}'"
                )
        else:
            # Without an override, final_route must equal initial_route
            actual_final = decision.get("final_route")
            if actual_final != expected_initial:
                errors.append(
                    f"final_decisions.json: ticket '{tid}' has no override but "
                    f"final_route '{actual_final}' differs from initial_route '{expected_initial}'"
                )

    # ── 10. evaluation_report.md contains all required sections ───────────────
    report_text = Path("evaluation_report.md").read_text(encoding="utf-8")
    for section in REQUIRED_REPORT_SECTIONS:
        if section not in report_text:
            errors.append(
                f"evaluation_report.md is missing required section: '{section}'"
            )

    # ── 11. llm_calls.jsonl contains both required stage types ────────────────
    stages_present = {c.get("stage") for c in llm_calls}
    for required_stage in ("draft_generation", "llm_review"):
        if required_stage not in stages_present:
            errors.append(
                f"llm_calls.jsonl: no records found for required stage '{required_stage}'"
            )

    # ── 12. Metrics sanity check ──────────────────────────────────────────────
    expected_total = len(tickets)
    if metrics.get("total_tickets") != expected_total:
        errors.append(
            f"metrics.json: total_tickets is {metrics.get('total_tickets')} "
            f"but tickets.json contains {expected_total} ticket(s)"
        )

    auto_count   = sum(1 for d in decisions if d.get("final_route") == "auto_send")
    human_count  = sum(1 for d in decisions if d.get("final_route") == "human_review")
    if metrics.get("auto_send_count") != auto_count:
        errors.append(
            f"metrics.json: auto_send_count is {metrics.get('auto_send_count')} "
            f"but final_decisions.json has {auto_count} auto_send decisions"
        )
    if metrics.get("human_review_count") != human_count:
        errors.append(
            f"metrics.json: human_review_count is {metrics.get('human_review_count')} "
            f"but final_decisions.json has {human_count} human_review decisions"
        )

    # ── Result ────────────────────────────────────────────────────────────────
    if errors:
        _fail(errors)
    else:
        print("VALIDATION PASSED")


def _fail(errors: list):
    """Print all errors and exit with a non-zero status."""
    print(f"\nVALIDATION FAILED — {len(errors)} error(s) found:\n", file=sys.stderr)
    for i, msg in enumerate(errors, 1):
        print(f"  {i}. {msg}", file=sys.stderr)
    print(file=sys.stderr)
    sys.exit(1)


if __name__ == "__main__":
    main()