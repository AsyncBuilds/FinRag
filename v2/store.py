"""SQLite storage for heading trees and section content."""

import json
import os
import sqlite3


class TreeStore:
    def __init__(self, db_path: str = "v2/tree.db"):
        os.makedirs(os.path.dirname(db_path) if os.path.dirname(db_path) else ".", exist_ok=True)
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self):
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS documents (
                doc_id TEXT PRIMARY KEY,
                company TEXT NOT NULL,
                year TEXT NOT NULL,
                source TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS sections (
                section_id TEXT PRIMARY KEY,
                doc_id TEXT NOT NULL,
                heading TEXT NOT NULL,
                heading_augmented TEXT,
                level INTEGER NOT NULL,
                parent_id TEXT,
                page_start INTEGER,
                preview TEXT,
                content TEXT NOT NULL,
                children TEXT,
                FOREIGN KEY (doc_id) REFERENCES documents(doc_id)
            );

            CREATE INDEX IF NOT EXISTS idx_sections_doc ON sections(doc_id);
            CREATE INDEX IF NOT EXISTS idx_sections_parent ON sections(parent_id);
        """)
        self.conn.commit()

    def save_document(self, tree: dict):
        doc_id = tree["doc_id"]

        self.conn.execute(
            "INSERT OR REPLACE INTO documents (doc_id, company, year, source) VALUES (?, ?, ?, ?)",
            (doc_id, tree["company"], tree["year"], tree["source"]),
        )

        for section in tree["sections"]:
            # section_id is scoped to doc: "3M_2015_10K::s_0"
            full_id = f"{doc_id}::{section['id']}"
            parent_full_id = f"{doc_id}::{section['parent_id']}" if section["parent_id"] else None
            children_full = [f"{doc_id}::{c}" for c in section.get("children", [])]

            self.conn.execute(
                """INSERT OR REPLACE INTO sections
                   (section_id, doc_id, heading, heading_augmented, level, parent_id,
                    page_start, preview, content, children)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    full_id,
                    doc_id,
                    section["heading"],
                    None,  # augmented heading filled by augment_headings step
                    section["level"],
                    parent_full_id,
                    section.get("page_start"),
                    section.get("preview", ""),
                    section.get("content", ""),
                    json.dumps(children_full),
                ),
            )

        self.conn.commit()

    def get_completed_docs(self) -> set[str]:
        rows = self.conn.execute("SELECT doc_id FROM documents").fetchall()
        return {row["doc_id"] for row in rows}

    def get_document(self, doc_id: str) -> dict | None:
        row = self.conn.execute(
            "SELECT * FROM documents WHERE doc_id = ?", (doc_id,)
        ).fetchone()
        return dict(row) if row else None

    def get_documents_for_company_year(self, company: str, years: list[str]) -> list[dict]:
        # Case-insensitive company match (handles PFIZER vs Pfizer)
        if not years:
            rows = self.conn.execute(
                "SELECT * FROM documents WHERE UPPER(company) = UPPER(?)", (company,)
            ).fetchall()
        else:
            placeholders = ",".join("?" for _ in years)
            rows = self.conn.execute(
                f"SELECT * FROM documents WHERE UPPER(company) = UPPER(?) AND year IN ({placeholders})",
                [company] + years,
            ).fetchall()
        return [dict(r) for r in rows]

    def get_sections_for_doc(self, doc_id: str) -> list[dict]:
        rows = self.conn.execute(
            "SELECT * FROM sections WHERE doc_id = ? ORDER BY section_id",
            (doc_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_section(self, section_id: str) -> dict | None:
        row = self.conn.execute(
            "SELECT * FROM sections WHERE section_id = ?", (section_id,)
        ).fetchone()
        return dict(row) if row else None

    def get_sections_by_ids(self, section_ids: list[str]) -> list[dict]:
        if not section_ids:
            return []
        placeholders = ",".join("?" for _ in section_ids)
        rows = self.conn.execute(
            f"SELECT * FROM sections WHERE section_id IN ({placeholders})",
            section_ids,
        ).fetchall()
        return [dict(r) for r in rows]

    def get_parent_section(self, section_id: str) -> dict | None:
        section = self.get_section(section_id)
        if section and section["parent_id"]:
            return self.get_section(section["parent_id"])
        return None

    def get_all_companies(self) -> list[str]:
        rows = self.conn.execute(
            "SELECT company, COUNT(*) as cnt FROM documents GROUP BY UPPER(company) ORDER BY UPPER(company)"
        ).fetchall()
        return [row["company"] for row in rows]

    def get_heading_tree(self, doc_id: str) -> list[dict]:
        sections = self.get_sections_for_doc(doc_id)
        # Sort numerically by the number after s_ (e.g. s_11 -> 11)
        sections.sort(key=lambda s: int(s["section_id"].split("::s_")[-1]))

        nodes = []
        for s in sections:
            display_heading = s["heading_augmented"] or s["heading"]
            nodes.append({
                "id": s["section_id"],
                "heading": display_heading,
                "preview": s["preview"],
                "level": s["level"],
                "children": json.loads(s["children"]) if s["children"] else [],
            })
        return nodes

    def format_tree_for_llm(self, doc_id: str) -> str:
        nodes = self.get_heading_tree(doc_id)

        lines = []
        for node in nodes:
            # Skip empty sections with no preview (noise like empty Table of Contents)
            preview = node["preview"]
            if not preview or len(preview.strip()) < 10:
                continue

            indent = "  " * node["level"]
            heading = node["heading"].replace("\n", " ").strip()
            sid = node["id"]

            line = f"{indent}[{sid}] {heading}"
            # Truncate preview to ~150 chars for compactness
            short = preview[:150].replace("\n", " ").strip()
            if len(preview) > 150:
                short += "..."
            line += f"\n{indent}  > {short}"
            lines.append(line)

        return "\n".join(lines)

    def update_heading_augmented(self, section_id: str, augmented: str):
        self.conn.execute(
            "UPDATE sections SET heading_augmented = ? WHERE section_id = ?",
            (augmented, section_id),
        )
        self.conn.commit()

    def get_sections_needing_augmentation(self, doc_id: str) -> list[dict]:
        rows = self.conn.execute(
            """SELECT * FROM sections
               WHERE doc_id = ? AND heading_augmented IS NULL
               ORDER BY section_id""",
            (doc_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def close(self):
        self.conn.close()
