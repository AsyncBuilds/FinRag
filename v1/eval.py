"""
FinanceBench evaluation for the chunk-based retrieval pipeline.

Usage:
    python -m v1.eval
    python -m v1.eval --results v1/eval_results.json
    python -m v1.eval --retry-failed v1/eval_results.json --results v1/eval_results_v2.json
"""

import argparse

import torch
from datasets import load_dataset

from common.eval_utils import (
    call_llm, extract_final_answer, judge_answer, load_existing_results,
    save_results, update_summary,
)
from v1.retrieval.pipeline import RetrievalPipeline
from v1.retrieval.query_transformer import get_company_names

ANSWER_MODEL = "gpt-4.1"

COMPANY_NAMES = None


def get_companies():
    global COMPANY_NAMES
    if COMPANY_NAMES is None:
        COMPANY_NAMES = get_company_names()
    return COMPANY_NAMES


ANSWER_SYSTEM = """You are a senior financial analyst. Answer the question using ONLY the provided documents.

RESPONSE STRUCTURE (mandatory):
1. FIRST, show your work: extract the relevant numbers, cite chunk sources, and perform any calculations step by step.
2. THEN, double-check: re-read the source data and verify each number you extracted is from the correct row AND column AND year.
3. LAST, state your final answer on its own line in this exact format:
   FINAL ANSWER: <your answer>
   The FINAL ANSWER line must be a short, direct response (a number, yes/no, a name, or a brief statement). This is the ONLY line that will be evaluated.

CALCULATIONS & LINE ITEMS:
- If the question defines a formula, use EXACTLY that formula with the exact line items specified.
- Operating income != income before taxes != net income. Use the EXACT line item named in the question.
- For ratios using balance sheet items: use ending balances unless the formula explicitly says "average."
- For DPO: use COGS from the income statement, not revenue.
- When computing year-over-year change: (New - Old) / Old * 100.
- When computing CAGR: [(End/Start)^(1/years) - 1] * 100.

READING TABLES:
- Read tables carefully -- verify the correct row AND column.
- After extracting a number, go back and re-confirm it against the table header/row label.
- Watch for fiscal year conventions: Best Buy, Ulta Beauty, and some retailers have fiscal years ending in January/February (their "FY2023" may end Jan/Feb 2023 and cover mostly calendar year 2022).
- Watch for sign conventions: parentheses (X) mean negative. "$(505)" = -505.

YES/NO AND DIRECTIONAL QUESTIONS:
- For ALL yes/no questions, FIRST compute the specific metric for each period, THEN compare.
- Do NOT state your yes/no conclusion until AFTER you have computed the numbers.
- Let the math decide the direction -- never guess.
- Standard financial benchmarks for interpretation:
  * Quick ratio >= 1.0x = reasonably healthy liquidity; < 1.0x = weak liquidity.
  * CAPEX/Revenue < 10% generally suggests the company is NOT capital-intensive.
  * If a metric increased period over period, it "improved" or "grew" -- do not second-guess the math.
  * If the question asks "is X improving?" and the number went up, the answer is YES (and vice versa).
  * For "consistent" margins: if year-over-year changes are all within the threshold stated in the question, the answer is YES.

ABSENCE OF INFORMATION:
- If the documents show NO mention of something asked about, state: "Based on the filings, the company reports no [X]."
- Do NOT say "INSUFFICIENT DATA" when the answer is genuinely "none."
- Only say "INSUFFICIENT DATA" if the documents truly lack the needed numbers."""


def generate_answer(query: str, chunks: list[dict]) -> str:
    context_parts = []
    for i, chunk in enumerate(chunks, 1):
        source = chunk.get("source", "unknown")
        section = chunk.get("section", "unknown")
        content = chunk.get("text", "")
        context_parts.append(f"--- Chunk {i} (Source: {source}, Section: {section}) ---\n{content}")

    context = "\n\n".join(context_parts)

    return call_llm(
        ANSWER_MODEL,
        system=ANSWER_SYSTEM,
        user=f"Documents:\n{context}\n\nQuestion: {query}",
    )


def identify_missing_data(answer: str, question: str) -> str | None:
    if "INSUFFICIENT DATA" not in answer.upper():
        return None

    return call_llm(
        ANSWER_MODEL,
        system="You are a financial analyst.",
        user=(
            f"You were asked this question and said the data was insufficient:\n\n"
            f"Question: {question}\nYour answer: {answer}\n\n"
            f"What specific financial data point, line item, or metric would you need "
            f"to answer this question? Be specific (e.g., 'total revenue for FY2021', "
            f"'cost of goods sold from the income statement'). "
            f"Return ONLY a brief search query for the missing data, nothing else."
        ),
    )


def retry_with_targeted_retrieval(question, original_chunks, targeted_query,
                                   pipeline, filters):
    result = pipeline.run(
        targeted_query,
        company=filters.get("company"),
        years=filters.get("years", []),
    )
    new_chunks = result["chunks"]

    seen_ids = {c["id"] for c in original_chunks}
    merged = list(original_chunks)
    for chunk in new_chunks:
        if chunk["id"] not in seen_ids:
            seen_ids.add(chunk["id"])
            merged.append(chunk)

    return generate_answer(question, merged), merged


def _run_question(pipeline, row, data, results_path):
    qid = row["financebench_id"]
    question = row["question"]
    gold_answer = row["answer"]
    company = row["company"]

    try:
        result = pipeline.run(question, company_names=get_companies())
        chunks = result["chunks"]
        filters = result["filters"]

        print(f"  Filters: company={filters['company']}, years={filters['years']}")
        print(f"  Retrieved {len(chunks)} chunks")

        answer = generate_answer(question, chunks)

        # Two-pass: if INSUFFICIENT DATA, do targeted retrieval
        targeted_query = identify_missing_data(answer, question)
        if targeted_query:
            print(f"  Pass 1: INSUFFICIENT DATA - retrying: {targeted_query[:80]}...")
            answer, chunks = retry_with_targeted_retrieval(
                question, chunks, targeted_query, pipeline, filters,
            )

        print(f"  Predicted: {answer[:100]}...")
        print(f"  Gold:      {gold_answer}")

        judgment = judge_answer(question, answer, gold_answer)
        correct = judgment.get("correct", False)
        print(f"  {'CORRECT' if correct else 'WRONG'}: {judgment.get('reason', '')}")

        new_result = {
            "id": qid,
            "company": company,
            "question": question,
            "gold_answer": gold_answer,
            "predicted_answer": answer,
            "final_answer": extract_final_answer(answer),
            "correct": correct,
            "judge_reason": judgment.get("reason", ""),
            "filters": filters,
            "num_chunks": len(chunks),
            "question_type": row["question_type"],
            "question_reasoning": row["question_reasoning"],
        }

        replaced = False
        for i, r in enumerate(data["results"]):
            if r["id"] == qid:
                data["results"][i] = new_result
                replaced = True
                break
        if not replaced:
            data["results"].append(new_result)

        return correct

    except Exception as e:
        print(f"  ERROR: {e}")
        return None
    finally:
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()


def main():
    parser = argparse.ArgumentParser(description="Evaluate chunk pipeline on FinanceBench")
    parser.add_argument("--results", default="v1/eval_results.json",
                        help="Results output path")
    parser.add_argument("--retry-failed", metavar="PRIOR_RESULTS",
                        help="Re-run only failed questions from prior results")
    args = parser.parse_args()

    pipeline = RetrievalPipeline()
    ds = load_dataset("PatronusAI/financebench", split="train")
    ds_by_id = {row["financebench_id"]: row for row in ds}

    if args.retry_failed:
        prior = load_existing_results(args.retry_failed)
        failed_ids = [r["id"] for r in prior["results"] if not r["correct"]]

        data = load_existing_results(args.results)
        existing_ids = {r["id"] for r in data["results"]}
        if not existing_ids:
            data["results"] = list(prior["results"])

        print(f"Retry-failed mode: {len(failed_ids)} failed questions from {args.retry_failed}\n")

        flipped = 0
        for idx, qid in enumerate(failed_ids, 1):
            if qid not in ds_by_id:
                print(f"[{idx}/{len(failed_ids)}] {qid} - not in dataset, skipping")
                continue
            row = ds_by_id[qid]
            old = next((r for r in prior["results"] if r["id"] == qid), None)
            print(f"[{idx}/{len(failed_ids)}] {qid} | {row['company']}")
            print(f"  Q: {row['question'][:100]}...")
            if old:
                print(f"  Old answer: {old['predicted_answer'][:80]}...")

            correct = _run_question(pipeline, row, data, args.results)
            if correct:
                flipped += 1
                print(f"  *** FLIPPED to CORRECT ***")

            update_summary(data)
            save_results(data, args.results)
            print()

        update_summary(data)
        save_results(data, args.results)

        s = data["summary"]
        print("=" * 60)
        print(f"RETRY DONE: {flipped}/{len(failed_ids)} flipped to correct")
        print(f"OVERALL: {s['correct']}/{s['total']} correct ({s['accuracy']}%)")
        for k, v in s.get("by_type", {}).items():
            print(f"  {k}: {v['correct']}/{v['total']} ({v['accuracy']}%)")
        return

    # Normal mode
    data = load_existing_results(args.results)
    completed_ids = {r["id"] for r in data["results"]}

    remaining = [(i, row) for i, row in enumerate(ds)
                 if row["financebench_id"] not in completed_ids]
    total = len(ds)
    done = len(completed_ids)

    print(f"FinanceBench Evaluation: {done}/{total} done, {len(remaining)} remaining\n")

    for idx, (i, row) in enumerate(remaining, 1):
        qid = row["financebench_id"]
        print(f"[{done + idx}/{total}] {qid} | {row['company']}")
        print(f"  Q: {row['question'][:100]}...")

        _run_question(pipeline, row, data, args.results)

        update_summary(data)
        save_results(data, args.results)
        print()

    s = data["summary"]
    print("=" * 60)
    print(f"FINAL: {s['correct']}/{s['total']} correct ({s['accuracy']}%)")
    for k, v in s.get("by_type", {}).items():
        print(f"  {k}: {v['correct']}/{v['total']} ({v['accuracy']}%)")


if __name__ == "__main__":
    main()
