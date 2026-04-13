"""
FinanceBench evaluation using the tree-based retrieval pipeline.

Usage:
    python -m v2.eval
    python -m v2.eval --db v2/tree.db --results v2/eval_results.json
    python -m v2.eval --retry-failed v2/eval_results_v3.json --results v2/eval_results_v4.json
"""

import argparse

import torch
from datasets import load_dataset

from common.eval_utils import (
    extract_final_answer, judge_answer, load_existing_results, save_results,
    update_summary,
)
from v2.retrieval import TreeRetrievalPipeline


def _run_question(pipeline, row, data, results_path):
    qid = row["financebench_id"]
    question = row["question"]
    gold_answer = row["answer"]
    company = row["company"]

    try:
        result = pipeline.run(question, company_hint=company)
        answer = result["answer"]
        filters = result["filters"]
        iterations = result["iterations"]
        n_sections = len(result["sections"])

        print(f"  Filters: {filters}")
        print(f"  Sections: {n_sections}, Iterations: {iterations}")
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
            "num_sections": n_sections,
            "iterations": iterations,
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
    parser = argparse.ArgumentParser(description="Evaluate tree-based retrieval on FinanceBench")
    parser.add_argument("--db", default="v2/tree.db", help="SQLite database path")
    parser.add_argument("--results", default="v2/eval_results.json", help="Results output path")
    parser.add_argument("--retry-failed", metavar="PRIOR_RESULTS",
                        help="Path to prior results JSON; re-runs only failed questions.")
    args = parser.parse_args()

    pipeline = TreeRetrievalPipeline(db_path=args.db)
    ds = load_dataset("PatronusAI/financebench", split="train")
    ds_by_id = {row["financebench_id"]: row for row in ds}

    # Retry-failed mode: re-run only questions that were wrong in a prior eval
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
                print(f"[{idx}/{len(failed_ids)}] {qid} - not found in dataset, skipping")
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

    # Normal mode: run all unevaluated questions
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
