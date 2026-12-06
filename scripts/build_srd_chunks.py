"""Parse official D&D 5e SRD 5.1 PDF (CC-BY-4.0) into indexed chunks for Baseline 2 (RAG)."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Dict, List

from pypdf import PdfReader


# Relevant SRD 5.1 sections (1-indexed page ranges in SRD_CC_v5.1.pdf)
# We index all pages covering Classes, Multiclassing, Equipment (Armor), Combat, Spellcasting, and Spell Descriptions.
def _detect_section(text: str, page_num: int) -> str:
    low = text.lower()
    if "multiclassing" in low and ("prerequisites" in low or "proficiencies" in low or "spell slots" in low):
        return "SRD 5.1 - Multiclassing"
    if "casting in armor" in low or "casting time" in low and "bonus action" in low:
        return "SRD 5.1 - Spellcasting"
    if "concentration" in low and "normal activity" in low:
        return "SRD 5.1 - Spellcasting (Concentration)"
    if "armor and shields" in low or ("heavy armor" in low and "plate" in low):
        return "SRD 5.1 - Equipment (Armor)"
    if "extra attack" in low and ("barbarian" in low or "fighter" in low or "paladin" in low):
        return "SRD 5.1 - Classes"
    if page_num <= 55:
        return "SRD 5.1 - Races & Classes"
    if page_num <= 66:
        return "SRD 5.1 - Multiclassing & Equipment"
    if page_num <= 90:
        return "SRD 5.1 - Equipment & Feats"
    if page_num <= 105:
        return "SRD 5.1 - Combat & Spellcasting"
    if page_num <= 195:
        return "SRD 5.1 - Spell Descriptions"
    return "SRD 5.1 - Appendix"


def chunk_text(text: str, chunk_size: int = 900, overlap: int = 150) -> List[str]:
    clean = re.sub(r"[ \t]+", " ", text)
    clean = re.sub(r"\n{3,}", "\n\n", clean).strip()
    if len(clean) <= chunk_size:
        return [clean] if clean else []

    chunks: List[str] = []
    start = 0
    while start < len(clean):
        end = min(len(clean), start + chunk_size)
        if end < len(clean):
            # Prefer breaking on newline or sentence boundary
            nl = clean.rfind("\n", start + chunk_size // 2, end)
            if nl != -1:
                end = nl
            else:
                dot = clean.rfind(". ", start + chunk_size // 2, end)
                if dot != -1:
                    end = dot + 1
        piece = clean[start:end].strip()
        if len(piece) >= 80:
            chunks.append(piece)
        if end >= len(clean):
            break
        start = max(end - overlap, start + 1)
    return chunks


def build_chunks(
    pdf_path: Path,
    output_path: Path,
    max_page: int = 195,
) -> List[Dict]:
    reader = PdfReader(str(pdf_path))
    total_pages = min(len(reader.pages), max_page)
    chunks: List[Dict] = []

    for idx in range(total_pages):
        page_num = idx + 1
        raw = reader.pages[idx].extract_text() or ""
        if not raw.strip():
            continue
        section = _detect_section(raw, page_num)
        for ci, piece in enumerate(chunk_text(raw)):
            chunks.append(
                {
                    "id": f"p{page_num}_c{ci}",
                    "page": page_num,
                    "section": section,
                    "text": piece,
                }
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(chunks, indent=2, ensure_ascii=False), encoding="utf-8")
    return chunks


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    pdf = root / "data" / "SRD_CC_v5.1.pdf"
    out = root / "data" / "srd_chunks.json"
    built = build_chunks(pdf, out)
    print(f"Built {len(built)} SRD 5.1 chunks -> {out}")
