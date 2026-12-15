import json
import os
import pandas as pd
from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract


def extract(ticket_id: str, text: str, max_attempts: int) -> dict:
    feedback = ""
    last_failure = ""
    total_prompt_chars = 0

    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback=feedback)
        total_prompt_chars += len(prompt)
        raw = mock_extract(prompt, ticket_id, attempt)

        try:
            parsed = parse(raw)
        except ValueError as exc:
            last_failure = "parse"
            feedback = f"Your previous response was invalid: {exc}"
            continue

        problems = check(parsed)
        if problems:
            last_failure = "validation"
            feedback = f"Your previous response was invalid: {'; '.join(problems)}"
            continue

        return {
            "ticket_id": ticket_id,
            "status": "accepted",
            "attempts": attempt,
            "failure_reason": "",
            "issue_type": parsed["issue_type"],
            "urgency": parsed["urgency"],
            "prompt_chars": total_prompt_chars,
        }

    return {
        "ticket_id": ticket_id,
        "status": "rejected",
        "attempts": max_attempts,
        "failure_reason": last_failure,
        "issue_type": "",
        "urgency": "",
        "prompt_chars": total_prompt_chars,
    }


def main():
    os.makedirs("outputs", exist_ok=True)
    tickets_df = pd.read_csv("data/clean/tickets.csv").sort_values("ticket_id").head(300).reset_index(drop=True)

    raw_texts = tickets_df["text"].astype(str).tolist()
    cleaned_texts = [clean_for_prompt(t) for t in raw_texts]

    chars_before = sum(len(t) for t in raw_texts)
    chars_after = sum(len(t) for t in cleaned_texts)
    reduction_pct = round(100.0 * (chars_before - chars_after) / chars_before, 2)
    prompt_cleaning = {
        "chars_before": int(chars_before),
        "chars_after": int(chars_after),
        "reduction_pct": reduction_pct,
    }
    with open("outputs/prompt_cleaning.json", "w", encoding="utf-8") as f:
        json.dump(prompt_cleaning, f, indent=2)

    tradeoff_rows = []
    results_max2 = None

    for max_att in [1, 2, 3]:
        records = []
        for tid, ctext in zip(tickets_df["ticket_id"], cleaned_texts):
            records.append(extract(tid, ctext, max_attempts=max_att))
        res_df = pd.DataFrame(records)
        accepted_cnt = int((res_df["status"] == "accepted").sum())
        rejected_cnt = int((res_df["status"] == "rejected").sum())
        mean_att = round(float(res_df["attempts"].sum()) / len(res_df), 4)
        tot_chars = int(res_df["prompt_chars"].sum())

        tradeoff_rows.append({
            "max_attempts": max_att,
            "accepted": accepted_cnt,
            "rejected": rejected_cnt,
            "mean_attempts": mean_att,
            "prompt_chars": tot_chars,
        })
        if max_att == 2:
            results_max2 = res_df.drop(columns=["prompt_chars"]).copy()

    pd.DataFrame(tradeoff_rows).to_csv("outputs/extraction_tradeoff.csv", index=False)
    results_max2.to_csv("outputs/extraction_results.csv", index=False)

    # Extraction quality against mapped ticket category
    cat_map = {
        "billing": "billing",
        "router": "technical",
        "roaming": "technical",
        "sim": "technical",
        "cancellation": "cancellation",
        "other": "other",
    }
    merged = pd.merge(
        results_max2[results_max2["status"] == "accepted"],
        tickets_df[["ticket_id", "category"]],
        on="ticket_id",
        how="inner",
    )
    mapped_cat = merged["category"].map(cat_map)
    agreement = round(float((merged["issue_type"] == mapped_cat).mean()), 4)
    quality_dict = {
        "accepted": int(len(merged)),
        "issue_type_agreement": agreement,
    }
    with open("outputs/extraction_quality.json", "w", encoding="utf-8") as f:
        json.dump(quality_dict, f, indent=2)

    print("E1 Extraction complete.")
    print("\nPrompt Cleaning:\n", json.dumps(prompt_cleaning, indent=2))
    print("\nExtraction Tradeoff:\n", pd.DataFrame(tradeoff_rows).to_string(index=False))
    print("\nExtraction Quality:\n", json.dumps(quality_dict, indent=2))


if __name__ == "__main__":
    main()