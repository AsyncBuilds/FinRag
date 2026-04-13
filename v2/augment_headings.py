"""
Augment opaque section headings with descriptive names (two-pass LLM).

Pass 1: LLM flags which headings are opaque vs clear.
Pass 2: For opaque headings, LLM generates descriptive names from content preview.

Usage:
    python -m v2.augment_headings
    python -m v2.augment_headings --db v2/tree.db
"""

import argparse
import json
import re
import time

from openai import OpenAI

from v2.store import TreeStore

LLM_MODEL = "gpt-4.1-mini"
MAX_RETRIES = 3
RETRY_DELAY = 15


def _call_llm(client: OpenAI, prompt: str) -> str:
    for attempt in range(MAX_RETRIES):
        try:
            resp = client.chat.completions.create(
                model=LLM_MODEL,
                temperature=0,
                messages=[{"role": "user", "content": prompt}],
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            if attempt < MAX_RETRIES - 1:
                print(f"    LLM error (attempt {attempt + 1}): {e}, retrying in {RETRY_DELAY}s...")
                time.sleep(RETRY_DELAY)
            else:
                raise


def _parse_json(text: str):
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return json.loads(text)


# Pass 1: Flag opaque headings

FLAG_PROMPT = """Below is a list of section headings from an SEC financial filing (10-K/10-Q/8-K).

Flag each heading as either "clear" or "opaque":
- "clear" = the heading already describes what the section is about, even if it starts with a code like "Item" or "Note"
- "opaque" = the heading is too vague to know what the section contains without reading the content

IMPORTANT: Read the FULL heading text, not just the prefix.
- "Item 7A. Quantitative and Qualitative Disclosures About Market Risk" -> CLEAR (the full title is descriptive)
- "Item 1A. Risk Factors" -> CLEAR (descriptive title after the item number)
- "Note 12 -- Revenue Recognition" -> CLEAR (topic is stated)
- "Note 7" -> OPAQUE (just a number, no topic)
- "Item 9A" -> OPAQUE (just a code, no description)
- "Overview" -> OPAQUE (too generic)
- "General" -> OPAQUE (too generic)
- "Other" -> OPAQUE (too generic)
- "Part II" -> OPAQUE (structural label only)
- "(Preamble)" -> OPAQUE
- "3M COMPANY" -> CLEAR (company name, no augmentation needed)
- "SIGNATURES" -> CLEAR (standard filing section)
- "Table of Contents" -> CLEAR (obvious purpose)

Headings:
{headings_json}

Return ONLY a JSON array with each heading's ID and flag:
[{{"id": "...", "flag": "clear"}}, {{"id": "...", "flag": "opaque"}}]"""


def flag_opaque_headings(client: OpenAI, sections: list[dict]) -> set[str]:
    """
    Pass 1: Send all headings to LLM, get back which ones are opaque.
    Returns set of section_ids flagged as opaque.
    """
    headings = [{"id": s["section_id"], "heading": s["heading"]} for s in sections]

    prompt = FLAG_PROMPT.format(headings_json=json.dumps(headings, indent=2))
    text = _call_llm(client, prompt)

    try:
        results = _parse_json(text)
        return {r["id"] for r in results if r.get("flag") == "opaque"}
    except (json.JSONDecodeError, KeyError) as e:
        print(f"    Parse error in pass 1: {e}")
        return set()


# Pass 2: Augment opaque headings

AUGMENT_PROMPT = """Below are opaque section headings from an SEC filing. For each, I provide the heading and the first few lines of its content.

Generate a descriptive name for each:
- Keep the ORIGINAL heading, append " -- " and a short descriptor (5-10 words)
- Example: "Note 7" + content about derivatives -> "Note 7 -- Derivative Instruments and Hedging"
- Example: "Item 1A" + content about risks -> "Item 1A -- Risk Factors"
- Example: "Overview" + content about company performance -> "Overview -- Annual Performance Summary"

Items:
{items_json}

Return ONLY a JSON array:
[{{"id": "...", "augmented": "..."}}]"""


def augment_opaque(client: OpenAI, sections: list[dict]) -> dict[str, str]:
    """
    Pass 2: Send opaque headings + previews, get back augmented names.
    Returns {section_id: augmented_heading}.
    """
    items = []
    for s in sections:
        preview = s["preview"] or s["content"][:300]
        items.append({
            "id": s["section_id"],
            "heading": s["heading"],
            "content_start": preview[:500],
        })

    prompt = AUGMENT_PROMPT.format(items_json=json.dumps(items, indent=2))
    text = _call_llm(client, prompt)

    try:
        results = _parse_json(text)
        return {r["id"]: r["augmented"] for r in results}
    except (json.JSONDecodeError, KeyError) as e:
        print(f"    Parse error in pass 2: {e}")
        return {}



def augment_document(client: OpenAI, store: TreeStore, doc_id: str) -> int:
    sections = store.get_sections_for_doc(doc_id)
    if not sections:
        return 0

    # Filter to only un-augmented sections
    pending = [s for s in sections if s["heading_augmented"] is None]
    if not pending:
        return 0

    # Pass 1: Flag opaque headings
    opaque_ids = flag_opaque_headings(client, pending)

    # Mark clear headings immediately (just copy original heading)
    clear_sections = [s for s in pending if s["section_id"] not in opaque_ids]
    for s in clear_sections:
        store.update_heading_augmented(s["section_id"], s["heading"])

    opaque_sections = [s for s in pending if s["section_id"] in opaque_ids]
    if not opaque_sections:
        return 0

    # Pass 2: Augment opaque headings with content preview
    augmented_map = augment_opaque(client, opaque_sections)

    count = 0
    for s in opaque_sections:
        aug = augmented_map.get(s["section_id"], s["heading"])
        store.update_heading_augmented(s["section_id"], aug)
        count += 1

    return count



def main():
    parser = argparse.ArgumentParser(description="Step 2: Augment opaque headings (2-pass LLM)")
    parser.add_argument("--db", default="v2/tree.db", help="SQLite database path")
    args = parser.parse_args()

    store = TreeStore(args.db)
    client = OpenAI()

    all_docs = store.get_completed_docs()
    docs_needing_work = []
    for doc_id in sorted(all_docs):
        sections = store.get_sections_needing_augmentation(doc_id)
        if sections:
            docs_needing_work.append(doc_id)

    print(f"Total documents: {len(all_docs)}")
    print(f"Needing augmentation: {len(docs_needing_work)}")

    if not docs_needing_work:
        print("All headings already augmented.")
        store.close()
        return

    total_augmented = 0
    failed = []

    for i, doc_id in enumerate(docs_needing_work, 1):
        print(f"[{i}/{len(docs_needing_work)}] {doc_id}...", end=" ")
        try:
            n = augment_document(client, store, doc_id)
            total_augmented += n
            print(f"{n} opaque headings augmented")
        except Exception as e:
            print(f"FAILED: {e}")
            failed.append(doc_id)

    store.close()
    print(f"\nDone. Augmented: {total_augmented} headings, Failed docs: {len(failed)}")


if __name__ == "__main__":
    main()
