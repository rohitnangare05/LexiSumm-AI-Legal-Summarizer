"""
Legal Preprocessor Module
Handles PDF/DOCX artifact removal, running header/footer removal,
broken word reconstruction, de-hyphenation, and legal text normalization.
"""

import re
import unicodedata
from typing import List, Tuple, Set, Dict


# Comprehensive legal split-word dictionary for broken PDF syllables
COMMON_LEGAL_SPLIT_WORDS = {
    "himsel f": "himself",
    "hersel f": "herself",
    "mysel f": "myself",
    "yoursel f": "yourself",
    "themsel ves": "themselves",
    "pe rson": "person",
    "pe rsons": "persons",
    "per son": "person",
    "per sons": "persons",
    "ac t": "act",
    "ac ts": "acts",
    "accor d": "accord",
    "des troys": "destroys",
    "des troy": "destroy",
    "des troyed": "destroyed",
    "de ceives": "deceives",
    "de ceive": "deceive",
    "de ceived": "deceived",
    "de ceiving": "deceiving",
    "con sequence": "consequence",
    "con sequences": "consequences",
    "defilem ent": "defilement",
    "inno cent": "innocent",
    "offenc e": "offence",
    "offenc es": "offences",
    "offens e": "offense",
    "offens es": "offenses",
    "excepti on": "exception",
    "excepti ons": "exceptions",
    "associat e": "associate",
    "associat es": "associates",
    "associat ed": "associated",
    "associat ion": "association",
    "b e en": "been",
    "b e": "be",
    "c lass": "class",
    "c lasses": "classes",
    "wro ngful": "wrongful",
    "wro ngfully": "wrongfully",
    "wro ng": "wrong",
    "wro ngs": "wrongs",
    "defen ce": "defence",
    "defen se": "defense",
    "li kely": "likely",
    "s light": "slight",
    "s lightly": "slightly",
    "consen t": "consent",
    "insa ne": "insane",
    "imma ture": "immature",
    "caus e": "cause",
    "caus es": "causes",
    "caus ed": "caused",
    "caus ing": "causing",
    "tha t": "that",
    "judg e": "judge",
    "judg es": "judges",
    "judg ment": "judgment",
    "judg ments": "judgments",
    "judic ial": "judicial",
    "cr iminal": "criminal",
    "cr iminals": "criminals",
    "cr iminally": "criminally",
    "crimi nal": "criminal",
    "crimi nals": "criminals",
    "crimi nally": "criminally",
    "punishm ent": "punishment",
    "punishm ents": "punishments",
    "punish able": "punishable",
    "impris onment": "imprisonment",
    "misinfor ms": "misinforms",
    "misinfor m": "misinform",
    "misinfor med": "misinformed",
    "misinfor mation": "misinformation",
    "misrepres ent": "misrepresent",
    "misrepres ents": "misrepresents",
    "misrepres ented": "misrepresented",
    "misrepres entation": "misrepresentation",
    "compel led": "compelled",
    "compel ling": "compelling",
    "jurisdict ion": "jurisdiction",
    "jurisdict ions": "jurisdictions",
    "restrain t": "restraint",
    "restrain ts": "restraints",
    "defamat ion": "defamation",
    "incitem ent": "incitement",
    "preamb le": "preamble",
    "provis o": "proviso",
    "provis os": "provisos",
    "illustrat ion": "illustration",
    "illustrat ions": "illustrations",
    "explanat ion": "explanation",
    "explanat ions": "explanations",
    "constitut ion": "constitution",
    "constitut ional": "constitutional",
    "governm ent": "government",
    "governm ents": "governments",
    "statut ory": "statutory",
    "agreem ent": "agreement",
    "agreem ents": "agreements",
    "liabilit y": "liability",
    "liabilit ies": "liabilities",
    "authorit y": "authority",
    "authorit ies": "authorities",
    "authori ty": "authority",
    "authori ties": "authorities",
    "execut ion": "execution",
    "execut ed": "executed",
    "execut ive": "executive",
    "proceedi ng": "proceeding",
    "proceedi ngs": "proceedings",
    "personat ion": "personation",
    "transact ion": "transaction",
    "transact ions": "transactions",
    "disaf fection": "disaffection",
    "assembl y": "assembly",
    "assembl ies": "assemblies",
    "propert y": "property",
    "proper ty": "property",
    "publi c": "public",
    "docum ent": "document",
    "docum ents": "documents",
    "docu ment": "document",
    "docu ments": "documents",
    "evidenc e": "evidence",
    "volun tarily": "voluntarily",
    "volun tary": "voluntary",
    "involun tarily": "involuntarily",
    "involun tary": "involuntary",
    "dishon estly": "dishonestly",
    "dishon est": "dishonest",
    "fraud ulently": "fraudulently",
    "fraud ulent": "fraudulent",
    "extor tion": "extortion",
    "cheati ng": "cheating",
    "forger y": "forgery",
    "intimi dation": "intimidation",
    "belves": "believes",
    "beli eves": "believes",
    "beli eve": "believe",
    "beli eved": "believed",
    "exe rcise": "exercise",
    "exe rcises": "exercises",
    "exe rcised": "exercised",
    "exe rcising": "exercising",
    "alar ming": "alarming",
    "alar med": "alarmed",
    "alar m": "alarm",
    "alar ms": "alarms",
    "se ction": "section",
    "se ctions": "sections",
    "sec tion": "section",
    "sec tions": "sections",
    "commit ted": "committed",
    "commit ting": "committing",
    "a scertaining": "ascertaining",
    "a scertain": "ascertain",
    "a scertained": "ascertained",
    "a scertains": "ascertains",
    "t o": "to",
    "i n": "in",
    "o f": "of",
    "o n": "on",
    "a t": "at",
    "i s": "is",
    "a s": "as",
    "i t": "it",
    "b y": "by",
    "o r": "or",
    "i f": "if",
    "h e": "he",
    "w e": "we",
    "m e": "me",
    "m y": "my",
    "u p": "up",
    "d o": "do",
    "s o": "so",
    "n o": "no",
}

# Pre-compiled high-speed regex matcher for dictionary splits
_COMPILED_SPLIT_PATTERN = re.compile(
    r'\b(' + '|'.join(re.escape(k) for k in sorted(COMMON_LEGAL_SPLIT_WORDS.keys(), key=len, reverse=True)) + r')\b',
    re.IGNORECASE
)

# Morphological Prefix & Root Patterns
_PREFIX_PATTERNS = [
    (re.compile(r'\b(cr)\s+(iminal|iminals|iminally)\b', re.I), r'\1\2'),
    (re.compile(r'\b(se|sec)\s+(ction|ctions)\b', re.I), r'\1\2'),
    (re.compile(r'\b(a)\s+(scertain|scertaining|scertained|scertains)\b', re.I), r'\1\2'),
    (re.compile(r'\b(pe)\s+(rson|rsons)\b', re.I), r'pe\2'),
    (re.compile(r'\b(per)\s+(son|sons|sonal|sonally|petrate|petrated)\b', re.I), r'\1\2'),
    (re.compile(r'\b(crimi)\s+(nal|nals|nally)\b', re.I), r'\1\2'),
    (re.compile(r'\b(punish)\s+(able|ment|ments)\b', re.I), r'\1\2'),
    (re.compile(r'\b(commit)\s+(ted|ting|ment|ments)\b', re.I), r'\1\2'),
    (re.compile(r'\b(himsel|hersel|mysel|yoursel|themsel)\s+(f|ves)\b', re.I), r'\1\2'),
    (re.compile(r'\b(offen|offenc|defen|defenc)\s+(ce|ces|se|ses|der|ders|sive|sively)\b', re.I), r'\1\2'),
    (re.compile(r'\b(volun|involun)\s+(tary|tarily)\b', re.I), r'\1\2'),
    (re.compile(r'\b(dishon)\s+(est|estly|esty)\b', re.I), r'\1\2'),
    (re.compile(r'\b(fraud)\s+(ulent|ulently)\b', re.I), r'\1\2'),
    (re.compile(r'\b(extor)\s+(tion|tioner|tionate)\b', re.I), r'\1\2'),
    (re.compile(r'\b(forg)\s+(ery|eries|er|ers)\b', re.I), r'\1\2'),
    (re.compile(r'\b(intimi)\s+(date|dated|dating|dation)\b', re.I), r'\1\2'),
    (re.compile(r'\b(con)\s+(sequence|sequences|sequent|sequently|tract|tracts|sent|current|currently|ceal|ceals|cealed|cealing)\b', re.I), r'\1\2'),
    (re.compile(r'\b(juris)\s+(diction|dictions|dictional)\b', re.I), r'\1\2'),
    (re.compile(r'\b(docu|docum)\s+(ment|ments|mentation)\b', re.I), r'\1\2'),
    (re.compile(r'\b(trans)\s+(action|actions)\b', re.I), r'\1\2'),
    (re.compile(r'\b(provi)\s+(so|sos|sion|sions)\b', re.I), r'\1\2'),
    (re.compile(r'\b(impris)\s+(on|onment|oned)\b', re.I), r'\1\2'),
    (re.compile(r'\b(associ)\s+(ate|ates|ated|ating|ation|ations)\b', re.I), r'\1\2'),
    (re.compile(r'\b(statut)\s+(e|es|ory)\b', re.I), r'\1\2'),
    (re.compile(r'\b(agre)\s+(e|es|ed|eing|ement|ements)\b', re.I), r'\1\2'),
    (re.compile(r'\b(liabil|authori|authorit)\s+(ty|ties|y|ies|zed|zation)\b', re.I), r'\1\2'),
    (re.compile(r'\b(execu)\s+(te|ted|ting|tion|tive)\b', re.I), r'\1\2'),
    (re.compile(r'\b(procee)\s+(d|ds|ding|dings|ded)\b', re.I), r'\1\2'),
    (re.compile(r'\b(assem)\s+(bly|blies|ble|bled)\b', re.I), r'\1\2'),
    (re.compile(r'\b(prop)\s+(erty|erties)\b', re.I), r'\1\2'),
    (re.compile(r'\b(evid)\s+(ence|entiary)\b', re.I), r'\1\2'),
    (re.compile(r'\b(judg)\s+(ment|ments|es)\b', re.I), r'\1\2'),
    (re.compile(r'\b(beli)\s+(eve|eves|eved|eving|ef)\b', re.I), r'\1\2'),
    (re.compile(r'\b(exe)\s+(rcise|rcises|rcised|rcising|cution)\b', re.I), r'\1\2'),
    (re.compile(r'\b(alar)\s+(m|ms|ming|med)\b', re.I), r'\1\2'),
    (re.compile(r'\b(inno)\s+(cent|cence|cently)\b', re.I), r'\1\2'),
    (re.compile(r'\b(des)\s+(troy|troys|troyed|troying|truction)\b', re.I), r'\1\2'),
    (re.compile(r'\b(de)\s+(ceive|ceives|ceived|ceiving|ception|ceit)\b', re.I), r'\1\2'),
    (re.compile(r'\b(wro)\s+(ng|ngs|ngful|ngfully)\b', re.I), r'\1\2'),
    (re.compile(r'\b(li)\s+(kely|kewise)\b', re.I), r'\1\2'),
    (re.compile(r'\b(s)\s+(light|lightly)\b', re.I), r'\1\2'),
    (re.compile(r'\b(insa)\s+(ne|nity)\b', re.I), r'\1\2'),
    (re.compile(r'\b(imma)\s+(ture|turity)\b', re.I), r'\1\2'),
    (re.compile(r'\b(caus)\s+(e|es|ed|ing)\b', re.I), r'\1\2'),
    (re.compile(r'\b(tha)\s+(t)\b', re.I), r'\1\2'),
    (re.compile(r'\b(misinfor)\s+(m|ms|med|mation)\b', re.I), r'\1\2'),
    (re.compile(r'\b(misrepres)\s+(ent|ents|ented|enting|entation)\b', re.I), r'\1\2'),
    (re.compile(r'\b(compel)\s+(led|ling|s)\b', re.I), r'\1\2'),
    (re.compile(r'\b(restrain)\s+(t|ts|ed|ing)\b', re.I), r'\1\2'),
    (re.compile(r'\b(defamat)\s+(ion|ory)\b', re.I), r'\1\2'),
    (re.compile(r'\b(incitem)\s+(ent|ents)\b', re.I), r'\1\2'),
    (re.compile(r'\b(preamb)\s+(le|les)\b', re.I), r'\1\2'),
    (re.compile(r'\b(illustrat)\s+(ion|ions|ive)\b', re.I), r'\1\2'),
    (re.compile(r'\b(explanat)\s+(ion|ions|ory)\b', re.I), r'\1\2'),
    (re.compile(r'\b(constitut)\s+(ion|ional|ed|ing)\b', re.I), r'\1\2'),
    (re.compile(r'\b(governm)\s+(ent|ents|ental)\b', re.I), r'\1\2'),
    (re.compile(r'\b(personat)\s+(ion|ing|e)\b', re.I), r'\1\2'),
    (re.compile(r'\b(disaf)\s+(fection|fected)\b', re.I), r'\1\2'),
    (re.compile(r'\b(publi)\s+(c|ck|cly|cation)\b', re.I), r'\1\2'),
    (re.compile(r'\b(cheati)\s+(ng)\b', re.I), r'\1\2'),
]

# Morphological Suffix Pattern
_SUFFIX_PATTERN = re.compile(
    r'\b([a-zA-Z]{2,})\s+(tion|tions|sion|sions|ment|ments|ing|ings|ed|ted|ded|med|ned|red|led|sed|ved|es|ses|ces|zes|al|ial|ally|ly|bly|ble|able|ible|ty|ity|ities|ence|ences|ance|ances|ness|nesses|ful|fully|less|lessly|ous|ously|ory|ary|ive|ively)\b',
    re.IGNORECASE
)

# Single letter orphan suffix pattern
_ORPHAN_SUFFIX_PATTERN = re.compile(
    r'\b([a-zA-Z]{3,})\s+([s|d|e|y|r|l|t|f])\b',
    re.IGNORECASE
)


# Pre-compiled high-speed regexes for line filtering and text normalization
_RE_PAGE_NUM = re.compile(r'^(?:page\s+)?\d+(?:\s+of\s+\d+)?$', re.IGNORECASE)
_RE_PAGE_DASH = re.compile(r'^[-–—]\s*\d+\s*[-–—]$')
_RE_HEADER_NUM_TEXT = re.compile(r'^\d+\s+[A-Z\s,–—\.\-]{3,}$')
_RE_HEADER_TEXT_NUM = re.compile(r'^[A-Z\s,–—\.\-]{3,}\s+\d+$')
_RE_HEADER_KEYWORD = re.compile(r'^(?:CHAPTER|PART|SECTION|ARTICLE|PREAMBLE)\b', re.IGNORECASE)
_RE_FOOTNOTE = re.compile(
    r'^\d+\.\s*(?:Subs\.|Ins\.|Rep\.|The brackets|The words|The original|The [A-Za-z\s]+ (?:has|have) been|See Gazette|Omitted|Repealed|Vide|Extended to|It has been|Illustrations?\s*\([a-z]\)|Explanation\s*\d+\s+omitted|Clause\s*\([a-z]\)\s+omitted|For Statement of Objects)',
    re.IGNORECASE
)
_RE_FOOTNOTE_AMEND = re.compile(r'(?:^|\n)\s*\d+\[\s*(\d+[A-Z]?)\.\s*')
_RE_INLINE_SEC = re.compile(r'([\.\]\)])\s+(\d{1,4}[A-Z]?\.\s+[A-Z"][^\n\:\.]{2,160}[\.:—–-])')
_RE_INLINE_CHAP = re.compile(r'([\.\]\)])\s+(CHAPTER\s+[IVXLCDM\d]+)')
_RE_HEADER_TAG = re.compile(
    r'^(?:CHAPTER|PART|SECTION|ARTICLE|CLAUSE|\d{1,4}[A-Z]?\.|\([a-z0-9]+\)|Explanation|Illustration|Exception|Proviso)\b',
    re.IGNORECASE
)
_RE_HYPHEN_BREAK = re.compile(r'(\b[a-zA-Z]{2,})-\s*\n\s*([a-zA-Z]{2,}\b)')
_RE_HYPHEN_INLINE = re.compile(r'(\b[a-zA-Z]{2,})-\s+([a-zA-Z]{2,}\b)')


def normalize_unicode(text: str) -> str:
    """Normalize unicode characters and standard legal quotation marks / dashes."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    # Fast string replacements
    text = text.replace("“", '"').replace("”", '"').replace("„", '"')
    text = text.replace("’", "'").replace("‘", "'").replace("`", "'")
    text = text.replace("\x97", " - ").replace("—", " - ").replace("–", " - ").replace("―", " - ")
    text = text.replace("•", "- ").replace("▪", "- ").replace("►", "- ")
    text = text.replace(". -", ". -").replace(".-", ". -")
    return text


def repair_broken_words(text: str) -> str:
    """
    Repairs split words and broken syllables caused by PDF line wrapping or font encoding.
    Applies regex morphology rules, syllable prefix rules, and dictionary replacement.
    """
    if not text:
        return ""

    # 1. Hyphenated line breaks: e.g. "con-\nsequence" or "crimi-\nnal"
    text = _RE_HYPHEN_BREAK.sub(r'\1\2', text)
    
    # 2. Hyphenated inline splits: e.g. "con- sequence" -> "consequence"
    text = _RE_HYPHEN_INLINE.sub(r'\1\2', text)

    # 3. High-speed dictionary replacement for known split pairs
    text = _COMPILED_SPLIT_PATTERN.sub(lambda m: COMMON_LEGAL_SPLIT_WORDS.get(m.group(0).lower(), m.group(0)), text)

    # 4. Known Prefix & Syllable Rules
    for pattern, repl in _PREFIX_PATTERNS:
        text = pattern.sub(repl, text)

    # 5. Suffix split repair
    text = _SUFFIX_PATTERN.sub(r'\1\2', text)

    # 6. Single letter orphan suffix repair
    text = _ORPHAN_SUFFIX_PATTERN.sub(r'\1\2', text)

    # Secondary dictionary pass to catch newly joined combinations
    text = _COMPILED_SPLIT_PATTERN.sub(lambda m: COMMON_LEGAL_SPLIT_WORDS.get(m.group(0).lower(), m.group(0)), text)

    return text


def clean_page_lines(page_lines: List[str]) -> List[str]:
    """
    Cleans individual lines from a PDF page by removing running headers, footers,
    page numbers, and footnote references. Preserves legal text content.
    """
    cleaned = []
    total_lines = len(page_lines)

    for i, line in enumerate(page_lines):
        line_str = line.strip()
        if not line_str:
            continue

        # Standalone page numbers (e.g., "1", "72", "Page 12", "- 12 -")
        if _RE_PAGE_NUM.match(line_str) or _RE_PAGE_DASH.match(line_str):
            continue

        # Running headers at top/bottom of page (e.g. "14 THE INDIAN PENAL CODE")
        if (i < 3 or i > total_lines - 4):
            if _RE_HEADER_NUM_TEXT.match(line_str) or _RE_HEADER_TEXT_NUM.match(line_str):
                continue
            if len(line_str) < 50 and line_str.isupper() and ('CODE' in line_str or 'ACT' in line_str or 'REPORT' in line_str or 'SECTIONS' in line_str):
                if not _RE_HEADER_KEYWORD.match(line_str):
                    continue

        # Footnote blocks at bottom of page (e.g. "1. Subs. by...", "1. The Act has been extended to...")
        if _RE_FOOTNOTE.match(line_str):
            continue

        cleaned.append(line_str)

    return cleaned


def clean_legal_text(text: str) -> str:
    """
    Main cleaning pipeline:
    1. Normalizes unicode and punctuation
    2. Strips page numbers, headers, footers, and footnote noise
    3. Breaks inline sections into separate paragraph blocks
    4. Repairs split and broken words
    5. Preserves structural paragraph breaks, section headers, and legal amendment markers
    """
    if not text:
        return ""

    text = normalize_unicode(text)

    # Normalize section numbers that begin with footnote amendments e.g. "1[293." -> "\n293."
    text = _RE_FOOTNOTE_AMEND.sub(r'\n\1. ', text)

    # Insert line breaks before inline section headings embedded within paragraphs
    text = _RE_INLINE_SEC.sub(r'\1\n\n\2', text)
    text = _RE_INLINE_CHAP.sub(r'\1\n\n\2', text)

    lines = text.split("\n")
    cleaned_lines = clean_page_lines(lines)

    reconstructed_blocks = []
    current_block = []

    for line_str in cleaned_lines:
        if not line_str:
            continue

        if _RE_HEADER_TAG.match(line_str):
            if current_block:
                reconstructed_blocks.append(" ".join(current_block))
                current_block = []
            reconstructed_blocks.append(line_str)
        else:
            current_block.append(line_str)

    if current_block:
        reconstructed_blocks.append(" ".join(current_block))

    full_text = "\n\n".join(reconstructed_blocks)
    full_text = repair_broken_words(full_text)
    full_text = re.sub(r'[ \t]+', ' ', full_text)
    full_text = re.sub(r'\n{3,}', '\n\n', full_text)

    return full_text.strip()
