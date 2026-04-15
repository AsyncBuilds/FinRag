"""
Tree-based retrieval pipeline.

Flow:
  1. Extract company + years from query
  2. Load heading trees for matched documents
  3. LLM selects relevant section IDs from heading tree
  4. Fetch section content from SQLite
  5. Generate answer with LLM
  6. If the LLM needs more context (cross-refs, insufficient data):
     - It returns section names/IDs it needs
     - Fetch those + optionally parent sections
     - Append to context and regenerate (max 3 iterations)

Context is append-only across iterations to enable prompt caching.
"""

import json
import os
import re
import time

from openai import OpenAI

from v2.store import TreeStore

ROUTER_MODEL = "gpt-4.1-mini"
ANSWER_MODEL = "gpt-4.1"
MAX_ITERATIONS = 3


def _call_llm(client: OpenAI, model: str, messages: list[dict],
              temperature: float = 0, max_tokens: int = None) -> str:
    kwargs = dict(model=model, temperature=temperature, messages=messages)
    if max_tokens:
        kwargs["max_tokens"] = max_tokens
    resp = client.chat.completions.create(**kwargs)
    return resp.choices[0].message.content.strip()


def _parse_json_response(text: str):
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return json.loads(text)


# Step 1: Extract company + years

FILTER_PROMPT = """Extract the company name and fiscal years from this financial question.

Available companies (use exact names from this list):
{companies}

Question: {question}

Return JSON only: {{"company": "EXACT_NAME_FROM_LIST", "years": ["2022", "2021"]}}

Rules:
- Match the company name EXACTLY from the list above
- Include comparison years (e.g., "FY2022 improvement" needs both 2021 and 2022)
- For multi-year questions (CAGR, average), include all years in the range
- If unclear, include +/-1 year"""


def extract_filters(client: OpenAI, question: str, companies: list[str]) -> dict:
    prompt = FILTER_PROMPT.format(
        companies=", ".join(companies),
        question=question,
    )
    text = _call_llm(client, ROUTER_MODEL, [{"role": "user", "content": prompt}])
    try:
        return _parse_json_response(text)
    except (json.JSONDecodeError, KeyError):
        return {"company": None, "years": []}


# Step 2: Route query to sections via heading tree

ROUTER_PROMPT = """You are a financial document navigator. Given a question and the heading tree of SEC filings, select the sections most likely to contain the answer.

QUESTION: {question}

DOCUMENT TREES:
{trees}

Return a JSON object with the section IDs that are relevant:
{{"section_ids": ["3M_2015_10K::s_5", "3M_2015_10K::s_42", ...]}}

Rules:
- Select ALL sections that might contain relevant data (financial statements, notes, MD&A discussion)
- For numerical questions, include both the financial statement AND any related notes
- For ratio/metric questions, include all sections with the component line items
- For qualitative questions (risk factors, acquisitions, legal), include the specific section
- When in doubt, INCLUDE -- better to retrieve too much than miss the answer
- Select 3-10 sections typically"""


def route_query(client: OpenAI, question: str, store: TreeStore,
                doc_ids: list[str], max_retries: int = 2) -> list[str]:
    trees = []
    for doc_id in doc_ids:
        doc = store.get_document(doc_id)
        tree_text = store.format_tree_for_llm(doc_id)
        trees.append(f"=== {doc['source']} ({doc['company']} {doc['year']}) ===\n{tree_text}")

    trees_combined = "\n\n".join(trees)
    prompt = ROUTER_PROMPT.format(question=question, trees=trees_combined)

    for attempt in range(max_retries):
        text = _call_llm(client, ROUTER_MODEL,
                         [{"role": "user", "content": prompt}],
                         max_tokens=4096)
        try:
            result = _parse_json_response(text)
            ids = (result.get("section_ids")
                   or result.get("sections")
                   or result.get("relevant_sections")
                   or result.get("ids")
                   or [])
            if ids:
                return ids
            if attempt < max_retries - 1:
                print(f"  Router returned empty, retrying ({attempt + 1}/{max_retries})...")
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            # Try to recover section IDs from truncated JSON
            fallback_ids = re.findall(r'[A-Z0-9_]+::s_\d+', text)
            if fallback_ids:
                print(f"  Router JSON truncated, recovered {len(fallback_ids)} section IDs via regex")
                return fallback_ids
            if attempt < max_retries - 1:
                print(f"  Router parse error: {e}, retrying ({attempt + 1}/{max_retries})...")
            else:
                print(f"  Router failed after {max_retries} attempts. Raw response: {text[:200]}")

    return []


# Step 3: Generate answer with iterative retrieval

ANSWER_SYSTEM = """You are a senior financial analyst. Answer the question using ONLY the provided document sections.

RESPONSE STRUCTURE (mandatory):
1. FIRST, show your work: extract the relevant numbers, cite section IDs, and perform any calculations step by step.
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

REQUESTING MORE DATA:
- If you find a cross-reference (e.g., "See Note 12", "Refer to Item 7") and need that section's content, OR if the provided sections don't contain sufficient data:
  Return a JSON block requesting more sections:
  ```json
  {{"need_sections": ["Note 12 -- description", "Item 7 -- MD&A"], "reason": "brief explanation"}}
  ```
  You may also request the PARENT section of any provided section for broader context.
- ONLY request sections that exist in the heading tree provided below.
- If you have enough data, just answer directly -- do NOT include the JSON block.

HEADING TREE (for reference when requesting additional sections):
{heading_tree}"""


MAX_CONTEXT_TOKENS = 128000


def _estimate_tokens(text: str) -> int:
    return len(text) // 4


def generate_answer(client: OpenAI, question: str, sections: list[dict],
                    heading_tree_text: str, iteration: int = 1) -> str:
    system = ANSWER_SYSTEM.format(heading_tree=heading_tree_text)
    system_tokens = _estimate_tokens(system)

    context_parts = []
    token_count = system_tokens + _estimate_tokens(question) + 200
    for s in sections:
        heading = s.get("heading_augmented") or s["heading"]
        source = s.get("doc_id", "unknown")
        part = f"=== [{s['section_id']}] {heading} (Source: {source}) ===\n{s['content']}"
        part_tokens = _estimate_tokens(part)
        if token_count + part_tokens > MAX_CONTEXT_TOKENS:
            break
        context_parts.append(part)
        token_count += part_tokens

    context = "\n\n".join(context_parts)

    user_msg = f"Document Sections:\n{context}\n\nQuestion: {question}"
    if iteration > 1:
        user_msg += "\n\n(Additional sections have been appended above based on your previous request.)"

    return _call_llm(client, ANSWER_MODEL, [
        {"role": "system", "content": system},
        {"role": "user", "content": user_msg},
    ])


def parse_section_request(answer: str) -> list[str] | None:
    match = re.search(r'\{[^{}]*"need_sections"\s*:\s*\[.*?\][^{}]*\}', answer, re.DOTALL)
    if not match:
        return None
    try:
        req = json.loads(match.group())
        return req.get("need_sections", [])
    except json.JSONDecodeError:
        return None


def find_sections_by_name(store: TreeStore, doc_ids: list[str],
                          requested_names: list[str]) -> list[str]:
    matched_ids = []
    for doc_id in doc_ids:
        sections = store.get_sections_for_doc(doc_id)
        all_section_ids = {s["section_id"] for s in sections}

        for req_name in requested_names:
            req_stripped = req_name.strip()
            req_lower = req_stripped.lower()

            # Direct section ID match (e.g. "GENERALMILLS_2022_10K::s_126")
            if req_stripped in all_section_ids:
                if req_stripped not in matched_ids:
                    matched_ids.append(req_stripped)
                continue

            # Section ID embedded in text (e.g. "s_126" or "DOC::s_126")
            sid_match = re.search(r'(\w+::s_\d+)', req_stripped)
            if sid_match and sid_match.group(1) in all_section_ids:
                if sid_match.group(1) not in matched_ids:
                    matched_ids.append(sid_match.group(1))
                continue

            # Heading substring match
            for s in sections:
                heading = (s.get("heading_augmented") or s["heading"]).lower()
                if req_lower in heading or heading in req_lower:
                    if s["section_id"] not in matched_ids:
                        matched_ids.append(s["section_id"])
                    break

            # Note/Item number match
            note_match = re.search(r"note\s+(\d+)", req_lower)
            item_match = re.search(r"item\s+(\d+[a-z]?)", req_lower)
            for s in sections:
                heading_lower = (s.get("heading_augmented") or s["heading"]).lower()
                if note_match and f"note {note_match.group(1)}" in heading_lower:
                    if s["section_id"] not in matched_ids:
                        matched_ids.append(s["section_id"])
                if item_match and f"item {item_match.group(1)}" in heading_lower:
                    if s["section_id"] not in matched_ids:
                        matched_ids.append(s["section_id"])

    return matched_ids


# Main pipeline

class TreeRetrievalPipeline:
    def __init__(self, db_path: str = "v2/tree.db"):
        self.store = TreeStore(db_path)
        self.client = OpenAI()
        self._companies = None

    @property
    def companies(self) -> list[str]:
        if self._companies is None:
            self._companies = self.store.get_all_companies()
        return self._companies

    def run(self, question: str, company_hint: str = None) -> dict:
        filters = extract_filters(self.client, question, self.companies)
        company = filters.get("company")
        years = filters.get("years", [])

        if not company and company_hint:
            hint_upper = company_hint.upper().replace(" ", "")
            for c in self.companies:
                if c.upper().replace(" ", "").replace("_", "") == hint_upper or \
                   hint_upper in c.upper().replace("_", "") or \
                   c.upper().replace("_", "") in hint_upper:
                    company = c
                    break
            if company:
                print(f"  Used company hint: {company_hint} -> {company}")

        print(f"  Company: {company}, Years: {years}")

        if not company:
            return {
                "answer": "INSUFFICIENT DATA - could not identify the company.",
                "sections": [],
                "filters": filters,
                "iterations": 0,
            }

        docs = self.store.get_documents_for_company_year(company, years)
        if not docs:
            docs = self.store.get_documents_for_company_year(company, [])
        if not docs:
            return {
                "answer": f"INSUFFICIENT DATA - no filings found for {company}.",
                "sections": [],
                "filters": filters,
                "iterations": 0,
            }

        doc_ids = [d["doc_id"] for d in docs]
        print(f"  Found {len(docs)} documents: {[d['doc_id'] for d in docs]}")

        tree_texts = []
        for doc_id in doc_ids:
            doc = self.store.get_document(doc_id)
            tree_texts.append(
                f"=== {doc['source']} ===\n{self.store.format_tree_for_llm(doc_id)}"
            )
        heading_tree_text = "\n\n".join(tree_texts)

        section_ids = route_query(self.client, question, self.store, doc_ids)
        print(f"  Router selected {len(section_ids)} sections")

        # Log which documents the router picked sections from
        by_doc = {}
        for sid in section_ids:
            doc_part = sid.split("::")[0] if "::" in sid else "unknown"
            by_doc.setdefault(doc_part, []).append(sid)
        for doc_part, sids in by_doc.items():
            print(f"    {doc_part}: {len(sids)} sections {sids}")

        if not section_ids:
            return {
                "answer": "INSUFFICIENT DATA - could not identify relevant sections.",
                "sections": [],
                "filters": filters,
                "iterations": 0,
            }

        all_section_ids = set(section_ids)
        sections = self.store.get_sections_by_ids(list(all_section_ids))

        # Log what was actually fetched from store
        fetched_ids = {s["section_id"] for s in sections}
        missing = all_section_ids - fetched_ids
        if missing:
            print(f"  WARNING: {len(missing)} section IDs not found in store: {missing}")
        print(f"  Fetched {len(sections)} sections from store")
        for s in sections:
            heading = (s.get("heading_augmented") or s["heading"])[:60]
            print(f"    [{s['section_id']}] {heading}")

        for iteration in range(1, MAX_ITERATIONS + 1):
            print(f"  Generation iteration {iteration}, {len(sections)} sections in context")

            answer = generate_answer(
                self.client, question, sections, heading_tree_text, iteration
            )

            requested = parse_section_request(answer)
            if not requested:
                print(f"  Final answer in iteration {iteration}")
                return {
                    "answer": answer,
                    "sections": sections,
                    "filters": filters,
                    "iterations": iteration,
                }

            print(f"  LLM requested more sections: {requested}")

            new_ids = find_sections_by_name(self.store, doc_ids, requested)

            for req in requested:
                if "parent" in req.lower():
                    for s in sections:
                        parent = self.store.get_parent_section(s["section_id"])
                        if parent and parent["section_id"] not in all_section_ids:
                            new_ids.append(parent["section_id"])

            truly_new = [sid for sid in new_ids if sid not in all_section_ids]
            if not truly_new:
                print(f"  No new sections found for request, returning current answer")
                answer = re.sub(
                    r'```json\s*\{[^{}]*"need_sections".*?\}\s*```', "", answer
                ).strip()
                return {
                    "answer": answer,
                    "sections": sections,
                    "filters": filters,
                    "iterations": iteration,
                }

            new_sections = self.store.get_sections_by_ids(truly_new)
            sections.extend(new_sections)
            all_section_ids.update(truly_new)
            print(f"  Added {len(new_sections)} new sections")

        answer = re.sub(
            r'```json\s*\{[^{}]*"need_sections".*?\}\s*```', "", answer
        ).strip()
        return {
            "answer": answer if "need_sections" not in answer else "INSUFFICIENT DATA",
            "sections": sections,
            "filters": filters,
            "iterations": MAX_ITERATIONS,
        }
