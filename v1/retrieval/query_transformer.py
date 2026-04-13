"""Query transformation: rewrite, HyDE, decomposition, and filter extraction."""

import json
import os
import re
import time

from openai import OpenAI, RateLimitError, APIStatusError

client = OpenAI()
MODEL_ID = "gpt-4o-mini"

MAX_RETRIES = 3
RETRY_DELAY = 10

_COMPANY_NAMES = None
_COMPANY_LOOKUP = None


def _call_llm(contents: str) -> str:
    for attempt in range(MAX_RETRIES):
        try:
            response = client.chat.completions.create(
                model=MODEL_ID,
                temperature=0.0,
                messages=[{"role": "user", "content": contents}],
            )
            return response.choices[0].message.content.strip()
        except (RateLimitError, APIStatusError) as e:
            if attempt < MAX_RETRIES - 1:
                print(f"  LLM retry {attempt + 1}/{MAX_RETRIES} after {RETRY_DELAY}s...")
                time.sleep(RETRY_DELAY)
            else:
                raise


def _normalize(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _build_company_lookup(names: list[str]) -> dict[str, str]:
    lookup = {}
    for name in names:
        norm = _normalize(name)
        lookup[norm] = name
        for suffix in ["inc", "corp", "corporation", "company", "co", "ltd", "llc", "plc"]:
            if norm.endswith(suffix):
                lookup[norm[:-len(suffix)]] = name
    return lookup


def get_company_names(pdf_dir: str = "pdfs") -> list[str]:
    global _COMPANY_NAMES, _COMPANY_LOOKUP
    if _COMPANY_NAMES is not None:
        return _COMPANY_NAMES

    companies = set()
    try:
        from v1.data.search_index import SearchIndex
        idx = SearchIndex()
        companies = set(idx.get_company_names())
    except Exception as e:
        print(f"Warning: could not load company names from OpenSearch: {e}")

    if not companies and os.path.isdir(pdf_dir):
        for fname in os.listdir(pdf_dir):
            if fname.endswith(".pdf"):
                match = re.match(r"^(.+?)_\d", fname)
                if match:
                    companies.add(match.group(1))

    _COMPANY_NAMES = sorted(companies)
    _COMPANY_LOOKUP = _build_company_lookup(_COMPANY_NAMES)
    return _COMPANY_NAMES


def match_company(extracted: str, company_names: list[str] = None) -> str | None:
    if not extracted:
        return None
    if company_names is None:
        company_names = get_company_names()

    global _COMPANY_LOOKUP
    if _COMPANY_LOOKUP is None:
        _COMPANY_LOOKUP = _build_company_lookup(company_names)

    if extracted in company_names:
        return extracted

    norm = _normalize(extracted)
    if norm in _COMPANY_LOOKUP:
        return _COMPANY_LOOKUP[norm]

    for suffix in ["inc", "corp", "corporation", "company", "co", "ltd", "llc", "plc"]:
        if norm.endswith(suffix):
            trimmed = norm[:-len(suffix)]
            if trimmed in _COMPANY_LOOKUP:
                return _COMPANY_LOOKUP[trimmed]

    for name in company_names:
        name_norm = _normalize(name)
        if norm in name_norm or name_norm in norm:
            return name

    for name in company_names:
        name_norm = _normalize(name)
        if len(name_norm) >= 3 and name_norm in norm:
            return name

    return None


def rewrite_query(query: str) -> str:
    return _call_llm(
        f"Rewrite this financial question to be more specific and "
        f"retrieval-friendly. Expand abbreviations, make implicit references "
        f"explicit, add relevant financial terminology. Return only the "
        f"rewritten question, nothing else.\n\nOriginal: {query}"
    )


def generate_hyde(query: str) -> str:
    return _call_llm(
        f"Generate a hypothetical passage from a financial document "
        f"(10-K or 10-Q filing) that would answer this question. Write it "
        f"as if it were extracted directly from an SEC filing. 2-3 sentences "
        f"only.\n\nQuestion: {query}"
    )


def decompose_query(query: str) -> list[str]:
    text = _call_llm(
        f"Analyze this financial question. If it requires multiple "
        f"pieces of information to answer, decompose it into simple "
        f"sub-questions. Each sub-question should ask for a raw fact that "
        f"would appear in a financial document. Do NOT include sub-questions "
        f"asking for calculations, ratios, or averages -- those are derived "
        f"values, not retrievable facts. Maximum 3 sub-questions. "
        f"If it is already simple, return it as-is.\n\n"
        f'Return ONLY a JSON array of strings, no explanation, no markdown.\n'
        f'Example: ["What was revenue in FY2022?", "What was PP&E at end of FY2021?"]\n\n'
        f"Question: {query}"
    )
    text = text.replace("```json", "").replace("```", "").strip()
    try:
        sub_queries = json.loads(text)
        return sub_queries if isinstance(sub_queries, list) else [query]
    except json.JSONDecodeError:
        return [query]


def transform_query(query: str) -> dict:
    rewritten = rewrite_query(query)
    hyde = generate_hyde(rewritten)
    sub_queries = decompose_query(rewritten)
    return {
        "original": query,
        "rewritten": rewritten,
        "hyde": hyde,
        "sub_queries": sub_queries,
    }


def extract_filters(query: str, company_names: list[str] = None) -> dict:
    if company_names is None:
        company_names = get_company_names()

    companies_str = ", ".join(company_names)
    text = _call_llm(
        f"Extract the company name and fiscal year(s) from this financial question.\n\n"
        f"For company, you MUST pick from this list ONLY: [{companies_str}]\n"
        f"For years, extract ALL fiscal years mentioned or needed to answer the question.\n"
        f"Include comparison years! For example:\n"
        f'- "FY2022 operating margin improvement" needs [2021, 2022] (to compare)\n'
        f'- "3-year average FY2018-FY2020" needs [2018, 2019, 2020]\n'
        f'- "FY2019 DPO using average payable between FY2018 and FY2019" needs [2018, 2019]\n'
        f'- "What drove revenue change in FY2022?" needs [2021, 2022]\n\n'
        f"Return ONLY a JSON object, no explanation, no markdown:\n"
        f'{{"company": "COMPANYNAME or null", "years": [2021, 2022] or []}}\n\n'
        f"Question: {query}"
    )
    text = text.replace("```json", "").replace("```", "").strip()
    try:
        result = json.loads(text)
        company = result.get("company")
        if company == "null" or company is None:
            company = None
        else:
            company = match_company(company, company_names)
        years = [str(y) for y in result.get("years", []) if y]
        return {"company": company, "years": years}
    except (json.JSONDecodeError, AttributeError):
        return {"company": None, "years": []}
