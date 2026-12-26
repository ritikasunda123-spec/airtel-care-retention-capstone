"""Validated ticket extraction with bounded retries and feedback."""
import json

import pandas as pd

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract


def extract(ticket_id, text, max_attempts):
    feedback = ""
    calls = 0
    chars = 0
    last_reason = None
    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback)
        chars += len(prompt)
        calls += 1
        raw = mock_extract(prompt, ticket_id, attempt)
        try:
            result = parse(raw)
        except ValueError:
            last_reason = "parse"
            problems = ["invalid JSON"]
        else:
            problems = check(result)
            if not problems:
                return {"ticket_id": ticket_id, "status": "accepted",
                        "attempts": attempt, "failure_reason": "",
                        "issue_type": result["issue_type"], "urgency": result["urgency"],
                        "calls": calls, "prompt_chars": chars}
            last_reason = "validation"
        feedback = "Your previous response was invalid: " + "; ".join(problems)
    return {"ticket_id": ticket_id, "status": "rejected",
            "attempts": max_attempts, "failure_reason": last_reason,
            "issue_type": "", "urgency": "", "calls": calls, "prompt_chars": chars}


CATEGORY_MAP = {"billing": "billing", "router": "technical", "roaming": "technical",
                "sim": "technical", "cancellation": "cancellation", "other": "other"}


def main():
    tickets = pd.read_csv("data/clean/tickets.csv", dtype=str, keep_default_na=False)
    tickets = tickets.sort_values("ticket_id").head(300)
    texts = tickets["text"].tolist()
    cleaned = [clean_for_prompt(t) for t in texts]
    before, after = sum(len(t) for t in texts), sum(len(t) for t in cleaned)

    tradeoff = []
    results_2 = None
    for max_attempts in (1, 2, 3):
        results = [extract(tid, txt, max_attempts)
                   for tid, txt in zip(tickets["ticket_id"], cleaned)]
        accepted = sum(r["status"] == "accepted" for r in results)
        calls = sum(r["calls"] for r in results)
        chars = sum(r["prompt_chars"] for r in results)
        tradeoff.append({
            "max_attempts": max_attempts, "accepted": accepted,
            "rejected": len(results) - accepted,
            "mean_attempts": round(calls / 300, 4), "prompt_chars": chars,
        })
        if max_attempts == 2:
            results_2 = results
    pd.DataFrame(tradeoff, columns=["max_attempts", "accepted", "rejected",
                                    "mean_attempts", "prompt_chars"]).to_csv(
        "outputs/extraction_tradeoff.csv", index=False)
    pd.DataFrame(results_2, columns=["ticket_id", "status", "attempts",
                                     "failure_reason", "issue_type", "urgency"]).to_csv(
        "outputs/extraction_results.csv", index=False)
    with open("outputs/prompt_cleaning.json", "w", encoding="utf-8") as f:
        json.dump({"chars_before": before, "chars_after": after,
                   "reduction_pct": round((before - after) / before * 100, 2)}, f, indent=2)
    cats = dict(zip(tickets["ticket_id"], tickets["category"]))
    acc = [r for r in results_2 if r["status"] == "accepted"]
    agreement = sum(r["issue_type"] == CATEGORY_MAP[cats[r["ticket_id"]]] for r in acc) / len(acc)
    with open("outputs/extraction_quality.json", "w", encoding="utf-8") as f:
        json.dump({"accepted": len(acc), "issue_type_agreement": agreement}, f, indent=2)
    print(pd.DataFrame(tradeoff).to_string(index=False))
    print("prompt cleaning:", before, after, round((before - after) / before * 100, 2))
    print("agreement:", agreement)


if __name__ == "__main__":
    main()
