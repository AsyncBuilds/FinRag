"""
Extract heading hierarchy and section content from Docling JSON files.

Reads parsed_docs/ and builds a SQLite database with documents and sections tables.
No LLM calls - pure extraction from Docling's document structure.

Usage:
    python -m v2.build_tree
    python -m v2.build_tree --input-dir parsed_docs --db v2/tree.db
"""

import argparse
import json
import os
import re
import sys
import time

from docling_core.types.doc import (
    DoclingDocument,
    SectionHeaderItem,
    TableItem,
    PictureItem,
    TextItem,
)

from v2.store import TreeStore
from common.table_formatter import format_table_structured


# Docling often splits financial statements into an empty parent section
# ("CONSOLIDATED STATEMENTS OF INCOME") followed by a content section with a
# generic heading ("(In thousands, except per share data)"). We fix this by
# prepending the parent heading onto the content section.
_FS_KEYWORDS = [
    'CONSOLIDATED STATEMENTS OF INCOME',
    'CONSOLIDATED STATEMENTS OF OPERATIONS',
    'CONSOLIDATED STATEMENTS OF EARNINGS',
    'CONSOLIDATED BALANCE SHEET',
    'CONSOLIDATED STATEMENTS OF FINANCIAL POSITION',
    'CONSOLIDATED STATEMENTS OF CASH FLOW',
    'CONSOLIDATED STATEMENTS OF COMPREHENSIVE',
    'CONSOLIDATED STATEMENTS OF STOCKHOLDERS',
    'CONSOLIDATED STATEMENTS OF SHAREHOLDERS',
    'CONSOLIDATED STATEMENTS OF EQUITY',
    'CONDENSED CONSOLIDATED STATEMENTS OF',
    'CONDENSED CONSOLIDATED BALANCE SHEET',
]


def _is_financial_statement_heading(heading: str) -> bool:
    h = heading.upper()
    return any(kw in h for kw in _FS_KEYWORDS)


def _is_generic_heading(heading: str) -> bool:
    if (heading.startswith('(')
            or heading in ('Index', 'Table of Contents')
            or heading.startswith('For the ')):
        return True
    if re.match(r'^(?:JANUARY|FEBRUARY|MARCH|APRIL|MAY|JUNE|JULY|AUGUST|'
                r'SEPTEMBER|OCTOBER|NOVEMBER|DECEMBER)\b', heading, re.IGNORECASE):
        return True
    words = heading.split()
    if (len(words) <= 6
            and not any(w.lower() in ['note', 'notes', 'consolidated', 'statement',
                                       'income', 'balance', 'cash', 'flow', 'operating']
                        for w in words)):
        return True
    return False


def _fix_financial_statement_headings(sections: list[dict]):
    for i in range(len(sections) - 1):
        curr = sections[i]
        nxt = sections[i + 1]

        # Current section must be empty with a financial statement heading
        if curr.get("content", "") and len(curr["content"]) > 0:
            continue
        if not _is_financial_statement_heading(curr["heading"]):
            continue

        # Next section must have content and a generic heading
        if not nxt.get("content", ""):
            continue
        if not _is_generic_heading(nxt["heading"]):
            continue

        # Prepend the meaningful heading
        parent_heading = curr["heading"].strip()
        child_heading = nxt["heading"].strip()
        if child_heading.startswith('('):
            nxt["heading"] = f"{parent_heading} {child_heading}"
        else:
            nxt["heading"] = parent_heading

        # Rebuild preview since heading changed
        content = nxt.get("content", "")
        preview_text = content[:300].strip()
        if len(content) > 300:
            last_period = preview_text.rfind(".")
            if last_period > 100:
                preview_text = preview_text[:last_period + 1]
        nxt["preview"] = preview_text


def extract_company_year(source: str) -> tuple[str, str]:
    company_match = re.match(r"^(.+?)_\d", source)
    company = company_match.group(1) if company_match else source
    year_match = re.search(r"_(\d{4})", source)
    year = year_match.group(1) if year_match else ""
    return company, year


def extract_tree(doc: DoclingDocument, source: str) -> dict:
    """
    Walk the DoclingDocument and build a heading tree with section content.

    Returns:
    {
        "doc_id": "3M_2015_10K",
        "company": "3M",
        "year": "2015",
        "source": "3M_2015_10K.pdf",
        "sections": [
            {
                "id": "s_0",
                "heading": "Item 1. Business",
                "level": 1,
                "parent_id": null,
                "page_start": 3,
                "preview": "first 2-3 lines...",
                "content": "full section text...",
                "children": ["s_1", "s_2"]
            },
            ...
        ]
    }
    """
    doc_id = source.replace(".pdf", "")
    company, year = extract_company_year(source)

    sections = []
    # Stack tracks the current heading chain: [(section_index, level)]
    heading_stack = []
    current_section_idx = None
    section_counter = 0

    for item, level in doc.iterate_items():
        # Get page number
        page_no = None
        if hasattr(item, "prov") and item.prov:
            page_no = item.prov[0].page_no

        if isinstance(item, SectionHeaderItem):
            heading_text = item.text.strip()
            if not heading_text:
                continue

            section_id = f"s_{section_counter}"
            section_counter += 1

            # Determine parent by level: pop stack until we find a lower level
            parent_id = None
            while heading_stack and heading_stack[-1][1] >= level:
                heading_stack.pop()
            if heading_stack:
                parent_id = sections[heading_stack[-1][0]]["id"]
                sections[heading_stack[-1][0]]["children"].append(section_id)

            section = {
                "id": section_id,
                "heading": heading_text,
                "level": level,
                "parent_id": parent_id,
                "page_start": page_no,
                "content_parts": [],
                "children": [],
            }
            sections.append(section)
            heading_stack.append((len(sections) - 1, level))
            current_section_idx = len(sections) - 1

        elif isinstance(item, TableItem):
            if current_section_idx is None:
                # Content before any heading - create a root section
                section_id = f"s_{section_counter}"
                section_counter += 1
                sections.append({
                    "id": section_id,
                    "heading": "(Preamble)",
                    "level": 0,
                    "parent_id": None,
                    "page_start": page_no,
                    "content_parts": [],
                    "children": [],
                })
                current_section_idx = len(sections) - 1

            try:
                table_text = format_table_structured(item, doc)
                sections[current_section_idx]["content_parts"].append(table_text)
            except Exception:
                if hasattr(item, "text") and item.text:
                    sections[current_section_idx]["content_parts"].append(item.text)

        elif isinstance(item, TextItem):
            text = item.text.strip() if item.text else ""
            if not text:
                continue

            if current_section_idx is None:
                section_id = f"s_{section_counter}"
                section_counter += 1
                sections.append({
                    "id": section_id,
                    "heading": "(Preamble)",
                    "level": 0,
                    "parent_id": None,
                    "page_start": page_no,
                    "content_parts": [],
                    "children": [],
                })
                current_section_idx = len(sections) - 1

            sections[current_section_idx]["content_parts"].append(text)

        elif isinstance(item, PictureItem):
            if current_section_idx is not None:
                sections[current_section_idx]["content_parts"].append("[Figure/Chart]")

    # Finalize: join content parts, generate preview
    for section in sections:
        parts = section.pop("content_parts")
        content = "\n\n".join(parts)
        section["content"] = content

        # Preview: first ~300 chars of content
        preview_text = content[:300].strip()
        if len(content) > 300:
            # Cut at last sentence boundary
            last_period = preview_text.rfind(".")
            if last_period > 100:
                preview_text = preview_text[: last_period + 1]
        section["preview"] = preview_text

    # Fix financial statement sections with generic headings
    _fix_financial_statement_headings(sections)

    return {
        "doc_id": doc_id,
        "company": company,
        "year": year,
        "source": source,
        "sections": sections,
    }


def main():
    parser = argparse.ArgumentParser(description="Step 1: Extract heading tree from Docling JSON")
    parser.add_argument("--input-dir", default="parsed_docs", help="Directory with Docling JSON files")
    parser.add_argument("--db", default="v2/tree.db", help="SQLite database path")
    args = parser.parse_args()

    input_dir = args.input_dir
    if not os.path.isdir(input_dir):
        print(f"Input directory not found: {input_dir}")
        sys.exit(1)

    store = TreeStore(args.db)
    completed = store.get_completed_docs()

    all_docs = sorted(f for f in os.listdir(input_dir) if f.endswith(".json"))
    remaining = [f for f in all_docs if f.replace(".json", "") not in completed]

    print(f"Total documents: {len(all_docs)}")
    print(f"Already processed: {len(completed)}")
    print(f"Remaining: {len(remaining)}")

    if not remaining:
        print("All documents already processed.")
        return

    failed = []
    total_sections = 0

    for i, doc_name in enumerate(remaining, 1):
        doc_path = os.path.join(input_dir, doc_name)
        source = doc_name.replace(".json", ".pdf")
        print(f"[{i}/{len(remaining)}] {doc_name}...", end=" ")
        t0 = time.time()

        try:
            doc = DoclingDocument.load_from_json(doc_path)
            tree = extract_tree(doc, source)
            store.save_document(tree)
            n = len(tree["sections"])
            total_sections += n
            elapsed = time.time() - t0
            print(f"{n} sections in {elapsed:.1f}s")
        except Exception as e:
            elapsed = time.time() - t0
            print(f"FAILED after {elapsed:.1f}s: {e}")
            failed.append(doc_name)

    store.close()
    print(f"\nDone. Processed: {len(remaining) - len(failed)}, "
          f"Failed: {len(failed)}, Total sections: {total_sections}")
    if failed:
        print("Failed:")
        for f in failed:
            print(f"  - {f}")


if __name__ == "__main__":
    main()
