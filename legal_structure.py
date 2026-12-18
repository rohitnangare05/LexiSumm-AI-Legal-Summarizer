"""
Legal Structure Module
Extracts and preserves document hierarchy:
Chapter/Part -> Section/Article/Clause -> Subsections -> Explanation -> Illustration -> Proviso.
Provides reliable section boundary detection, section-aware chunking, and candidate isolation.
"""

import re
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field


@dataclass
class LegalSection:
    section_id: str                 # e.g., "Section 94", "Article 19", "Clause 3", "General"
    title: str                      # e.g., "Act to which a person is compelled by threats"
    chapter: str                    # e.g., "CHAPTER IV: GENERAL EXCEPTIONS"
    body_text: str                  # Main rule/enactment text
    explanations: List[str] = field(default_factory=list)
    exceptions: List[str] = field(default_factory=list)
    illustrations: List[str] = field(default_factory=list)
    provisos: List[str] = field(default_factory=list)
    raw_text: str = ""

    def get_full_content(self, include_metadata: bool = True) -> str:
        """Returns structured full text for this section."""
        parts = []
        if include_metadata and self.section_id:
            header = self.section_id
            if self.title:
                header += f" ({self.title})"
            parts.append(header)
        
        if self.body_text:
            parts.append(self.body_text)
        
        for exp in self.explanations:
            parts.append(f"{exp}")
        for exc in self.exceptions:
            parts.append(f"{exc}")
        for ill in self.illustrations:
            parts.append(f"{ill}")
        for prv in self.provisos:
            parts.append(f"{prv}")
            
        return "\n".join(parts)


class LegalDocumentParser:
    """
    Generic legal document structure parser.
    Works for Acts, Codes, Deeds, Pleadings, Articles, Case Law, and Reports.
    Detects section boundaries accurately so sentences cannot cross section boundaries.
    """

    # Section start patterns:
    # 1. "94. Act to which a person is compelled by threats.—"
    # 2. "SECTION 94: Act to which...", "Section 94. Act..."
    # 3. "Article 19. Freedom of speech...", "Clause 4. Indemnification..."
    SECTION_HEADER_PATTERN = re.compile(
        r'(?:^|\n)\s*(?:(?:SECTION|Section|SEC\.|Sec\.|Article|ARTICLE|Art\.|Clause|CLAUSE)\s+)?'
        r'(\d{1,4}[A-Z]?)\s*[\.:—–-]\s*([A-Z"][^\n]{2,120}?)(?:\s*[\.\:—–-]+\s*|\n)',
        re.MULTILINE
    )

    # Chapter / Part pattern
    CHAPTER_PATTERN = re.compile(
        r'(?:^|\n)\s*(CHAPTER|PART)\s+([IVXLCDM\d]+)\s*[\.:—–-]?\s*([^\n]*)',
        re.IGNORECASE | re.MULTILINE
    )

    @classmethod
    def filter_table_of_contents(cls, text: str) -> str:
        """
        Removes Table of Contents / 'ARRANGEMENT OF SECTIONS' blocks
        if the document also contains the full enactment body.
        """
        enactment_match = re.search(
            r'(?:ACT\s+NO\.\s*\d+\s+OF\s+\d+|It\s+is\s+enacted\s+as\s+follows|WHEREAS\s+it\s+is\s+expedient\s+to\s+provide|\[\s*\d+[a-z]{0,2}\s+[A-Za-z]+,\s*\d{4}\s*\]\s*[\r\n]+CHAPTER\s+I)',
            text,
            re.IGNORECASE
        )
        if enactment_match and enactment_match.start() > 500:
            return text[enactment_match.start():].strip()

        toc_match = re.search(r'ARRANGEMENT OF SECTIONS|TABLE OF CONTENTS|\bCONTENTS\b', text, re.IGNORECASE)
        if toc_match:
            enactment_match = re.search(
                r'(?:ACT\s+NO\.\s*\d+|It\s+is\s+enacted\s+as\s+follows|WHEREAS\s+it\s+is\s+expedient|\b1\.\s+Title and extent)',
                text[toc_match.end():],
                re.IGNORECASE
            )
            if enactment_match and enactment_match.start() > 500:
                start_body = toc_match.end() + enactment_match.start()
                return text[start_body:].strip()

        return text

    @classmethod
    def parse_document(cls, text: str) -> List[LegalSection]:
        """
        Parses a legal document into structured LegalSection units with strict boundary isolation.
        """
        cleaned_text = cls.filter_table_of_contents(text)
        cleaned_text = re.sub(r'(?:^|\n)\s*\d+\[\s*(\d+[A-Z]?)\.\s*', r'\n\1. ', cleaned_text)
        cleaned_text = re.sub(r'(?<=\S)\s+(\d{1,4}[A-Z]?\.\s+[A-Z"][^\n\:\.]{2,160}[\.:—–-])', r'\n\n\1', cleaned_text)
        cleaned_text = re.sub(r'(?<=\S)\s+(CHAPTER\s+[IVXLCDM\d]+)', r'\n\n\1', cleaned_text)
        sections: List[LegalSection] = []

        # Find all Chapter / Part positions
        chapters = []
        for ch_match in cls.CHAPTER_PATTERN.finditer(cleaned_text):
            ch_type = ch_match.group(1).upper()
            ch_num = ch_match.group(2)
            ch_title = ch_match.group(3).strip()
            ch_label = f"{ch_type} {ch_num}"
            if ch_title:
                ch_label += f": {ch_title}"
            chapters.append((ch_match.start(), ch_label))

        def get_chapter_for_pos(pos: int) -> str:
            current_ch = ""
            for ch_pos, ch_label in chapters:
                if ch_pos <= pos:
                    current_ch = ch_label
                else:
                    break
            return current_ch

        # Find all section headers
        matches = list(cls.SECTION_HEADER_PATTERN.finditer(cleaned_text))

        if not matches or len(matches) < 2:
            return cls._parse_narrative_or_custom(cleaned_text)

        # Filter out false positive footnote notes that are not statutory sections
        FOOTNOTE_TITLE_PREFIXES = (
            "subs.", "ins.", "rep.", "the brackets", "the words", "the word", "certain words",
            "the original", "see gazette", "omitted", "repealed", "vide", "extended to", "it has been",
            "the act has been", "the provisions of", "for statement of objects", "illustrations",
            "explanation", "clause", "cl.", "sec.", "s."
        )
        valid_matches = []
        for m in matches:
            sec_title_raw = m.group(2).strip().lower()
            if any(sec_title_raw.startswith(p) for p in FOOTNOTE_TITLE_PREFIXES):
                continue
            valid_matches.append(m)

        for i, match in enumerate(valid_matches):
            sec_num = match.group(1)
            sec_title = match.group(2).strip()
            sec_title = re.sub(r'[\.:—–-]+$', '', sec_title).strip()
            sec_title = sec_title.strip('"\'')

            start_pos = match.end()
            end_pos = valid_matches[i + 1].start() if i + 1 < len(valid_matches) else len(cleaned_text)

            section_body_raw = cleaned_text[start_pos:end_pos].strip()
            chapter_name = get_chapter_for_pos(match.start())

            # Parse sub-elements within this section
            explanations, exceptions, illustrations, provisos, main_body = cls._extract_sub_elements(section_body_raw)

            sec = LegalSection(
                section_id=f"Section {sec_num}" if sec_num else "Section",
                title=sec_title,
                chapter=chapter_name,
                body_text=main_body,
                explanations=explanations,
                exceptions=exceptions,
                illustrations=illustrations,
                provisos=provisos,
                raw_text=cleaned_text[match.start():end_pos].strip()
            )
            sections.append(sec)

        return sections

    @classmethod
    def _extract_sub_elements(cls, text: str) -> Tuple[List[str], List[str], List[str], List[str], str]:
        """Extracts explanations, exceptions, illustrations, provisos and returns remaining body."""
        explanations = []
        exceptions = []
        illustrations = []
        provisos = []

        lines = [l.strip() for l in re.split(r'[\r\n]+', text) if l.strip()]
        body_paras = []
        current_sub_type = None

        for line in lines:
            if re.match(r'^Explanation\b', line, re.IGNORECASE):
                explanations.append(line)
                current_sub_type = 'explanation'
            elif re.match(r'^Exception\b', line, re.IGNORECASE):
                exceptions.append(line)
                current_sub_type = 'exception'
            elif re.match(r'^(?:Illustrations?|\([a-z]\)\s+[A-Z])\b', line, re.IGNORECASE):
                illustrations.append(line)
                current_sub_type = 'illustration'
            elif re.match(r'^Provided\b', line, re.IGNORECASE):
                provisos.append(line)
                current_sub_type = 'proviso'
            elif current_sub_type == 'illustration' and (re.match(r'^\([a-z0-9]+\)', line) or re.match(r'^[A-Z],\s+in\s+the\s+exercise|^[A-Z]\s+(?:commits|fires|beats|strikes|delivers)\b', line)):
                illustrations.append(line)
            elif current_sub_type == 'explanation' and re.match(r'^\([0-9]+\)', line):
                explanations.append(line)
            else:
                current_sub_type = None
                body_paras.append(line)

        main_body = " ".join(body_paras)
        return explanations, exceptions, illustrations, provisos, main_body

    @classmethod
    def _parse_narrative_or_custom(cls, text: str) -> List[LegalSection]:
        """
        Parses legal essays, deeds, contracts, or judgments using paragraph / header heuristics.
        """
        sections: List[LegalSection] = []
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

        current_heading = "General"
        current_paras = []

        for p in paragraphs:
            heading_match = re.match(r'^(\d+[\.\)]|[A-Z\s]{4,}|[A-Z][a-zA-Z\s]{2,40}:)\s*(.*)', p)
            if heading_match and len(p) < 100 and not p.endswith('.'):
                if current_paras:
                    sections.append(LegalSection(
                        section_id=current_heading,
                        title="",
                        chapter="",
                        body_text=" ".join(current_paras),
                        raw_text="\n\n".join(current_paras)
                    ))
                    current_paras = []
                current_heading = p
            else:
                current_paras.append(p)

        if current_paras:
            sections.append(LegalSection(
                section_id=current_heading,
                title="",
                chapter="",
                body_text=" ".join(current_paras),
                raw_text="\n\n".join(current_paras)
            ))

        return sections


def filter_sections_by_chapter(sections: List[LegalSection], chapter_query: str) -> List[LegalSection]:
    """
    Returns strictly the sections belonging to the specified chapter/part.
    Matches by chapter number (e.g. 'IV', '4', 'CHAPTER IV') or title keyword.
    """
    query_clean = chapter_query.strip().lower()
    matched = []
    for s in sections:
        ch_lower = s.chapter.lower()
        if not ch_lower:
            continue
        if query_clean in ch_lower:
            matched.append(s)
        else:
            # Match Roman numeral or number e.g. "Chapter 4" matches "CHAPTER IV"
            roman_map = {"1": "i", "2": "ii", "3": "iii", "4": "iv", "5": "v", "6": "vi",
                         "7": "vii", "8": "viii", "9": "ix", "10": "x", "11": "xi", "12": "xii",
                         "13": "xiii", "14": "xiv", "15": "xv", "16": "xvi", "17": "xvii",
                         "18": "xviii", "19": "xix", "20": "xx", "21": "xxi", "22": "xxii", "23": "xxiii"}
            for arab, rom in roman_map.items():
                if f"chapter {arab}" in query_clean and f"chapter {rom}" in ch_lower:
                    matched.append(s)
                    break
    return matched


def get_section_by_id(sections: List[LegalSection], section_id_query: str) -> Optional[LegalSection]:
    """
    Returns strictly the LegalSection matching the specified section ID/number (e.g., 'Section 94' or '94').
    """
    num_match = re.search(r'\d+[A-Z]?', section_id_query, re.IGNORECASE)
    target_num = num_match.group(0).lower() if num_match else section_id_query.strip().lower()

    for s in sections:
        s_num = re.search(r'\d+[A-Z]?', s.section_id, re.IGNORECASE)
        if s_num and s_num.group(0).lower() == target_num:
            return s
        if s.section_id.lower() == section_id_query.strip().lower():
            return s
    return None


def chunk_by_legal_sections(
    sections: List[LegalSection],
    max_tokens_per_chunk: int = 500,
    tokenizer_func=None
) -> List[Dict[str, Any]]:
    """
    Groups legal sections into logical, token-bounded chunks.
    Ensures that related sections and subsections remain contiguous and never split abruptly.
    """
    chunks = []
    current_chunk_text = []
    current_chunk_sections = []
    current_token_count = 0

    def estimate_tokens(txt: str) -> int:
        if tokenizer_func:
            return len(tokenizer_func(txt))
        return max(1, int(len(txt.split()) * 1.3))

    for sec in sections:
        sec_text = sec.get_full_content(include_metadata=True)
        if not sec_text or len(sec_text.split()) < 5:
            continue

        sec_tokens = estimate_tokens(sec_text)

        # If single section exceeds max_tokens, split by sub-elements
        if sec_tokens > max_tokens_per_chunk:
            if current_chunk_text:
                chunks.append({
                    "text": "\n\n".join(current_chunk_text),
                    "sections": current_chunk_sections,
                    "token_count": current_token_count
                })
                current_chunk_text = []
                current_chunk_sections = []
                current_token_count = 0

            sub_parts = [sec.body_text] + sec.explanations + sec.illustrations + sec.provisos
            sub_chunk = []
            sub_count = 0
            for part in sub_parts:
                if not part:
                    continue
                part_tok = estimate_tokens(part)
                if sub_count + part_tok > max_tokens_per_chunk and sub_chunk:
                    chunks.append({
                        "text": f"[{sec.section_id} - {sec.title}]\n" + "\n".join(sub_chunk),
                        "sections": [sec.section_id],
                        "token_count": sub_count
                    })
                    sub_chunk = [part]
                    sub_count = part_tok
                else:
                    sub_chunk.append(part)
                    sub_count += part_tok

            if sub_chunk:
                chunks.append({
                    "text": f"[{sec.section_id} - {sec.title}]\n" + "\n".join(sub_chunk),
                    "sections": [sec.section_id],
                    "token_count": sub_count
                })
            continue

        if current_token_count + sec_tokens > max_tokens_per_chunk and current_chunk_text:
            chunks.append({
                "text": "\n\n".join(current_chunk_text),
                "sections": current_chunk_sections,
                "token_count": current_token_count
            })
            current_chunk_text = [sec_text]
            current_chunk_sections = [sec.section_id]
            current_token_count = sec_tokens
        else:
            current_chunk_text.append(sec_text)
            current_chunk_sections.append(sec.section_id)
            current_token_count += sec_tokens

    if current_chunk_text:
        chunks.append({
            "text": "\n\n".join(current_chunk_text),
            "sections": current_chunk_sections,
            "token_count": current_token_count
        })

    return chunks
