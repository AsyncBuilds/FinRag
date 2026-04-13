"""Shared evaluation utilities for FinanceBench: LLM calls, judging, results I/O."""

import json
import os
import re
import time

from openai import OpenAI, RateLimitError, APIStatusError

JUDGE_MODEL = "gpt-4o-mini"
MAX_RETRIES = 3
RETRY_DELAY = 10

client = OpenAI()


def call_llm(model: str, system: str, user: str) -> str:
    for attempt in range(MAX_RETRIES):
        try:
            response = client.chat.completions.create(
                model=model,
                temperature=0.0,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            )
            return response.choices[0].message.content.strip()
        except (RateLimitError, APIStatusError) as e:
            if attempt < MAX_RETRIES - 1:
                print(f"  Retry {attempt + 1}/{MAX_RETRIES} after {RETRY_DELAY}s ({e})")
                time.sleep(RETRY_DELAY)
            else:
                raise


def extract_final_answer(predicted: str) -> str:
    """Extract the FINAL ANSWER line from the predicted response."""
    match = re.search(r'FINAL ANSWER:\s*(.+?)(?:\n|$)', predicted, re.IGNORECASE)
    if match:
        return match.group(1).strip()

    # Fallback patterns for self-corrected answers
    for pattern in [
        r'\*\*Final [Aa]nswer:?\*\*:?\s*(.+?)(?:\n|$)',
        r'(?:Correction|Corrected|Revised)[:\s]+(.+?)(?:\n|$)',
    ]:
        match = re.search(pattern, predicted)
        if match:
            return match.group(1).strip()

    return predicted


def judge_answer(question: str, predicted: str, gold: str) -> dict:
    final_answer = extract_final_answer(predicted)

    text = call_llm(
        JUDGE_MODEL,
        system="""You are an evaluation judge. Determine if the predicted answer is correct by comparing it to the gold (reference) answer.

Rules:
- Numbers must match within 5% relative tolerance OR minor rounding differences are acceptable
- A difference of 0.1 or less on a number (e.g., 42.70 vs 42.69, 93.89 vs 93.86) is ALWAYS acceptable
- Equivalent representations are all acceptable: "$1,577" = "$1577.00" = "1,577 million" = "1.577 billion"
- Fractions, decimals, and percentages are interchangeable: "11 of 14" = "79%" = "0.79"
- Ratios and percentages are interchangeable: "0.01" = "1%" when context makes this clear
- The predicted answer may contain additional explanation -- judge ONLY the core answer
- If the predicted answer is a superset of the gold answer, that is CORRECT
- If the gold answer can be reasonably inferred from the predicted answer, that is CORRECT
- For yes/no or directional answers, the conclusion must match
- If the predicted answer says "INSUFFICIENT DATA" or fails to answer, mark as incorrect
- If the answer contains a self-correction, judge the FINAL stated answer, not the initial one

Return ONLY a JSON object: {"correct": true/false, "reason": "brief explanation"}""",
        user=f"Question: {question}\nGold answer: {gold}\nPredicted answer (final): {final_answer}\nFull response (for context): {predicted[:500]}",
    )

    text = text.replace("```json", "").replace("```", "").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"correct": False, "reason": f"Judge parse error: {text}"}


def load_existing_results(results_path: str) -> dict:
    if os.path.exists(results_path):
        with open(results_path) as f:
            return json.load(f)
    return {"results": [], "summary": {}}


def save_results(data: dict, results_path: str):
    with open(results_path, "w") as f:
        json.dump(data, f, indent=2)


def group_accuracy(results: list, key: str) -> dict:
    groups = {}
    for r in results:
        group = r.get(key) or "unknown"
        if group not in groups:
            groups[group] = {"total": 0, "correct": 0}
        groups[group]["total"] += 1
        if r["correct"]:
            groups[group]["correct"] += 1
    for g in groups.values():
        g["accuracy"] = round(g["correct"] / g["total"] * 100, 2) if g["total"] else 0
    return groups


def update_summary(data: dict):
    all_results = data["results"]
    if all_results:
        correct_count = sum(1 for r in all_results if r["correct"])
        data["summary"] = {
            "total": len(all_results),
            "correct": correct_count,
            "accuracy": round(correct_count / len(all_results) * 100, 2),
            "by_type": group_accuracy(all_results, "question_type"),
            "by_reasoning": group_accuracy(all_results, "question_reasoning"),
        }
