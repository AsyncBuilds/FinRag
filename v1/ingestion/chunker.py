"""Section-aware chunking with structured table formatting.

Groups content by Docling section headers. Each chunk gets its heading
prepended so BM25 and embedding search can match on section context.
Tables use structured key-value formatting instead of Docling's markdown.
"""

import re
import uuid

from docling_core.types import DoclingDocument
from docling_core.types.doc import SectionHeaderItem, TableItem, TextItem

from common.table_formatter import format_table_structured


# Section type classification for search filtering
_CORE_FINANCIAL_PATTERNS = [
    "balance sheet", "statement of financial position", "financial position",
    "statement of income", "statement of operation", "statement of earning",
    "statement of cash flow", "cash flows from",
]

_SECTION_TYPE_RULES = [
    (_CORE_FINANCIAL_PATTERNS, "financial_statement", True),
    (["comprehensive income", "stockholders' equity", "shareholders' equity",
      "changes in equity", "changes in stockholders"], "financial_statement", False),
    (["management's discussion", "management discussion", "md&a",
      "results of operations", "liquidity and capital", "capital resources",
      "financial performance", "business overview", "financial condition",
      "critical accounting", "operating result", "financial review",
      "overview", "comparison of", "commentary"], "mda", False),
    (["risk factor"], "risk_factors", False),
    (["independent registered public accounting", "report of independent",
      "auditor", "internal control over financial reporting"], "audit", False),
    (["executive officer", "board of director", "corporate governance",
      "compensation", "director and officer"], "executive_info", False),
    (["exhibit", "signature", "certification",
      "power of attorney", "sarbanes-oxley"], "exhibits", False),
]


def classify_section(section: str) -> tuple[str, bool]:
    """Classify a section heading into (section_type, is_core_financial)."""
    s = section.lower().strip()

    for patterns, stype, is_core in _SECTION_TYPE_RULES:
        if any(p in s for p in patterns):
            if stype == "financial_statement" and is_core and "comprehensive" in s:
                continue
            return stype, is_core

    # Notes to financial statements
    if re.match(r"^note\s?\d|^notes\s", s) or "footnote" in s:
        return "notes", False
    if s.startswith("note ") or "notes to" in s:
        return "notes", False

    # SEC form items
    if re.match(r"^item\s+\d", s):
        if "item 7" in s or "item 2" in s:
            return "mda", False
        if "item 1a" in s:
            return "risk_factors", False
        if "item 8" in s:
            return "financial_statement", False

    return "other", False


def chunk_document(doc: DoclingDocument, max_tokens: int = 400) -> list[dict]:
    """Walk the document and build section-aware chunks.

    Content is grouped by section header. When a section's accumulated
    content exceeds max_tokens, it is split with overlap. Each chunk's
    text field includes the section heading as a prefix.
    """
    source = doc.origin.filename if doc.origin else "unknown"

    # Accumulate content per section, then flush when a new section starts
    sections = []
    current_heading = "(Preamble)"
    current_parts = []

    for item, level in doc.iterate_items():
        if isinstance(item, SectionHeaderItem):
            heading = item.text.strip()
            if not heading:
                continue
            # Flush previous section
            if current_parts:
                sections.append((current_heading, list(current_parts)))
                current_parts = []
            current_heading = heading

        elif isinstance(item, TableItem):
            try:
                table_text = format_table_structured(item, doc)
            except Exception:
                try:
                    table_text = item.export_to_markdown(doc)
                except Exception:
                    table_text = item.text if hasattr(item, "text") and item.text else ""
            if table_text.strip():
                current_parts.append(("table", table_text.strip()))

        elif isinstance(item, TextItem):
            text = item.text.strip() if item.text else ""
            if text:
                current_parts.append(("text", text))

    # Flush last section
    if current_parts:
        sections.append((current_heading, list(current_parts)))

    # Build chunks from sections
    chunks = []
    for heading, parts in sections:
        section_type, is_core = classify_section(heading)
        section_chunks = _build_section_chunks(
            heading, parts, source, section_type, is_core, max_tokens,
        )
        chunks.extend(section_chunks)

    return chunks


def _build_section_chunks(heading: str, parts: list[tuple[str, str]],
                          source: str, section_type: str,
                          is_core: bool, max_tokens: int) -> list[dict]:
    """Convert a section's parts into one or more chunks.

    Tables always get their own chunk. Text parts are grouped together
    and split if they exceed max_tokens.
    """
    chunks = []
    text_buffer = []

    def flush_text():
        if not text_buffer:
            return
        combined = "\n\n".join(text_buffer)
        text_buffer.clear()
        for piece in _split_with_heading(heading, combined, max_tokens):
            chunks.append(_make_chunk(piece, "text", heading, source,
                                       section_type, is_core))

    for part_type, content in parts:
        if part_type == "table":
            flush_text()
            # Tables get the heading prefix too
            table_with_heading = f"[{heading}]\n{content}"
            chunks.append(_make_chunk(table_with_heading, "table", heading,
                                       source, section_type, is_core,
                                       original=content))
        else:
            text_buffer.append(content)

    flush_text()
    return chunks


def _split_with_heading(heading: str, text: str, max_tokens: int,
                        overlap: int = 50) -> list[str]:
    """Split text into chunks, each prefixed with the section heading."""
    prefix = f"[{heading}]\n"
    # Reserve tokens for the prefix
    prefix_tokens = len(prefix.split())
    effective_max = max_tokens - prefix_tokens

    words = text.split()
    if len(words) <= effective_max:
        return [f"{prefix}{text}"]

    pieces = []
    start = 0
    while start < len(words):
        end = start + effective_max
        chunk_text = " ".join(words[start:end])
        pieces.append(f"{prefix}{chunk_text}")
        start += effective_max - overlap

    return pieces


def _make_chunk(text: str, chunk_type: str, section: str, source: str,
                section_type: str, is_core: bool,
                original: str = None) -> dict:
    return {
        "id": str(uuid.uuid4()),
        "type": chunk_type,
        "text": text,
        "original": original,
        "metadata": {
            "section": section,
            "section_type": section_type,
            "is_core_financial": is_core,
            "source": source,
        },
    }
