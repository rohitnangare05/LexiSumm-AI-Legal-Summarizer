"""
Legal Summarizer Module
Provides document-level, chapter-level, and section-level legal summarization.
Integrates Sumy extractive algorithms (LSA, LexRank, Luhn) and Seq2Seq abstractive models (BART / T5).
Implements document-level synthesis pipeline with key concept extraction, structured context
formulation, semantic coverage validation, and synthesis fallbacks.
"""

import os
import re
import docx2txt
from PyPDF2 import PdfReader
import nltk
from typing import Optional, Dict, Any, List, Set, Tuple

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)
try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab', quiet=True)

# Sumy extractive algorithms & tokenizers (Core algorithms maintained)
from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.lsa import LsaSummarizer
from sumy.summarizers.lex_rank import LexRankSummarizer
from sumy.summarizers.luhn import LuhnSummarizer
from sumy.nlp.stemmers import Stemmer
from sumy.utils import get_stop_words

# Modular Pipeline Additions (Preprocessing, Structure Detection, Validation)
from legal_preprocessor import clean_legal_text, repair_broken_words, clean_page_lines
from legal_structure import (
    LegalDocumentParser,
    LegalSection,
    chunk_by_legal_sections,
    filter_sections_by_chapter,
    get_section_by_id
)
from summary_validator import SummaryValidator


# ----------------------------------------
# Lazy-loaded models (loaded on first use)
# ----------------------------------------
MODEL_NAME = "facebook/bart-large-cnn"
CUSTOM_MODEL_PATH = "./legal_summarization_outputs/legal_summarizer_model"

tokenizer = None
model = None
abstractive_summarizer = None


def _load_models():
    """Load PyTorch models lazily on first use."""
    global tokenizer, model, abstractive_summarizer
    
    if tokenizer is not None:
        return
    
    try:
        import torch
        # Configure multi-threaded CPU tensor operations
        if not torch.cuda.is_available():
            num_threads = min(8, os.cpu_count() or 4)
            torch.set_num_threads(num_threads)

        from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
        
        device = 0 if torch.cuda.is_available() else -1
        model_source = CUSTOM_MODEL_PATH if os.path.exists(CUSTOM_MODEL_PATH) else MODEL_NAME
        tokenizer = AutoTokenizer.from_pretrained(model_source)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_source)
        try:
            abstractive_summarizer = pipeline(
                "summarization",
                model=model,
                tokenizer=tokenizer,
                device=device
            )
        except Exception:
            def _custom_summarizer(inputs, max_length=140, min_length=40, do_sample=False, batch_size=4, num_beams=1, **kwargs):
                if isinstance(inputs, str):
                    inputs = [inputs]
                results = []
                for i in range(0, len(inputs), batch_size):
                    batch = inputs[i:i + batch_size]
                    encoded = tokenizer(batch, return_tensors="pt", truncation=True, padding=True, max_length=512)
                    if device >= 0:
                        encoded = {k: v.to(device) for k, v in encoded.items()}
                    inference_ctx = torch.inference_mode if hasattr(torch, 'inference_mode') else torch.no_grad
                    with inference_ctx():
                        gen_kwargs = {
                            "max_length": max_length,
                            "min_length": min_length,
                            "do_sample": do_sample,
                            "num_beams": num_beams,
                            "no_repeat_ngram_size": kwargs.get("no_repeat_ngram_size", 3),
                            "early_stopping": kwargs.get("early_stopping", True),
                            "length_penalty": kwargs.get("length_penalty", 1.4)
                        }
                        outputs = model.generate(**encoded, **gen_kwargs)
                    decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)
                    for text in decoded:
                        results.append({"summary_text": text})
                return results
            
            abstractive_summarizer = _custom_summarizer
    except Exception as e:
        print(f"Warning: Could not load PyTorch models: {e}")
        print("Extractive summarization methods will still work")
        tokenizer = False


# ----------------------------------------------------
# Text Cleaner — Enhanced with dehyphenation & artifact removal
# ----------------------------------------------------
def clean_text(text: str) -> str:
    """Cleans legal text, repairs broken words, removes page noise."""
    return clean_legal_text(text)


# ----------------------------------------------------
# Extract PDF / DOCX / TXT with Line-level artifact filtering
# ----------------------------------------------------
def extract_text(path: str) -> str:
    """Extracts raw text from PDF, DOCX, or TXT while removing page artifacts."""
    if path.endswith(".pdf"):
        reader = PdfReader(path)
        extracted_pages = []
        for page in reader.pages:
            try:
                page_raw = page.extract_text()
                if page_raw:
                    lines = page_raw.split("\n")
                    cleaned_lines = clean_page_lines(lines)
                    extracted_pages.append("\n".join(cleaned_lines))
            except Exception:
                pass
        combined = "\n\n".join(extracted_pages)
        return clean_legal_text(combined)

    elif path.endswith(".docx"):
        raw_doc = docx2txt.process(path)
        return clean_legal_text(raw_doc)

    else:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return clean_legal_text(f.read())


# ----------------------------------------------------
# Chunk text into manageable batches (structure-aware)
# ----------------------------------------------------
def chunk_text(text: str, max_tokens: int = 500) -> List[str]:
    """Structure-aware chunking preserving legal section boundaries."""
    _load_models()
    cleaned = clean_legal_text(text)
    sections = LegalDocumentParser.parse_document(cleaned)

    tok_func = (lambda s: tokenizer.encode(s, truncation=True, max_length=512)) if (tokenizer and tokenizer is not False) else None
    structured_chunks = chunk_by_legal_sections(sections, max_tokens_per_chunk=max_tokens, tokenizer_func=tok_func)

    if structured_chunks:
        return [c["text"] for c in structured_chunks]

    if not tokenizer or tokenizer is False:
        words = cleaned.split()
        chunks = []
        for i in range(0, len(words), max_tokens):
            chunks.append(' '.join(words[i:i + max_tokens]))
        return chunks
    
    tokens = tokenizer.encode(cleaned, truncation=True, max_length=max_tokens)
    chunks = []
    for i in range(0, len(tokens), max_tokens):
        chunk = tokenizer.decode(tokens[i:i + max_tokens], skip_special_tokens=True)
        chunks.append(chunk)
    return chunks


# ----------------------------------------------------
# Candidate Sentence Filtering & Deduplication
# ----------------------------------------------------
def _filter_candidate_sentence(sentence: str) -> bool:
    """Filters out invalid candidates (TOC remnants, page numbers, citation fragments)."""
    s = sentence.strip()
    if len(s) < 20:
        return False
    if re.match(r'^(page\s+)?\d+(\s+of\s+\d+)?$', s, re.IGNORECASE):
        return False
    if re.match(r'^\d+\s+[A-Z\s,–—\.\-]{3,}$', s):
        return False
    if re.search(r'\.{4,}', s):
        return False
    if re.match(r'^\d+\.\s*(?:Subs\.|Ins\.|See Gazette|Repealed|Vide|Omitted|For Statement)', s, re.IGNORECASE):
        return False
    return True


def _deduplicate_sentences(sentences: List[str]) -> List[str]:
    """Removes duplicate or near-identical sentences."""
    unique = []
    seen_tokens = []

    for s in sentences:
        words = set(re.findall(r'\b[a-zA-Z]{3,}\b', s.lower()))
        if not words:
            continue
        is_dup = False
        for st in seen_tokens:
            sim = len(words & st) / max(1, len(words | st))
            if sim > 0.75:
                is_dup = True
                break
        if not is_dup:
            unique.append(s)
            seen_tokens.append(words)

    return unique


def _get_sumy_summarizer(algorithm: str):
    """Instantiates the requested Sumy summarizer with English stemmer and stopwords."""
    stemmer = Stemmer("english")
    if algorithm == 'lexrank':
        summarizer = LexRankSummarizer(stemmer)
    elif algorithm == 'luhn':
        summarizer = LuhnSummarizer(stemmer)
    else:
        summarizer = LsaSummarizer(stemmer)
    summarizer.stop_words = get_stop_words("english")
    return summarizer


# ----------------------------------------------------
# Section-Level Candidate Extraction & Representative Ranking
# ----------------------------------------------------
def _extract_representative_sections(
    sections: List[LegalSection],
    target_count: int,
    algorithm: str = 'lsa'
) -> List[Tuple[LegalSection, str]]:
    """
    High-speed candidate sentence extraction and representative ranking.
    Extracts each section's operative provision in O(1) time, then performs
    a single global ranking pass using the selected Sumy algorithm (LSA/LexRank/Luhn).
    Preserves strict candidate isolation and document order.
    """
    sec_summaries: List[Tuple[LegalSection, str]] = []

    max_sents_per_sec = max(1, (target_count // max(1, len(sections))) + 1) if len(sections) < target_count else 1

    for sec in sections:
        sec_body = sec.body_text.strip()
        sec_body = re.sub(r'CHAPTER\s+[IVXLCDM\d]+[^\n\.\:]{0,80}', '', sec_body, flags=re.IGNORECASE).strip()
        sec_body_clean = re.sub(r'\d+\[([^\]]+)\]', r'\1', sec_body)
        sec_body_clean = re.sub(r'\[\s*Vide\s+[^\]]+\]', '', sec_body_clean, flags=re.IGNORECASE)

        if len(sec_body_clean.split()) < 8 or sec_body_clean.isupper():
            continue
        if sec_body_clean.lower().startswith("rep. by") or sec_body_clean.lower().startswith("[rep."):
            continue
        if re.match(r'^(?:Illustrations?|\([a-z]\)|[A-Z],\s+in\s+the\s+exercise|[A-Z]\s+(?:commits|fires|beats|strikes|delivers))\b', sec_body_clean, re.I):
            continue

        parts = [p.strip() for p in re.split(r'(?<=[\.\?\!])\s+', sec_body_clean) if len(p.strip()) > 15]
        candidates = parts[:max_sents_per_sec] if parts else [sec_body_clean[:180]]

        for cand in candidates:
            cand_clean = re.sub(r'CHAPTER\s+[IVXLCDM\d]+[^\n\.\:]{0,80}', '', cand, flags=re.IGNORECASE).strip()
            if re.match(r'^(?:Illustrations?|\([a-z]\))\b', cand_clean, re.I):
                continue

            if len(cand_clean.split()) >= 6 and _filter_candidate_sentence(cand_clean):
                sec_summaries.append((sec, cand_clean))

    if not sec_summaries:
        return []

    if len(sec_summaries) <= target_count:
        return sec_summaries

    # Single global ranking pass using Sumy (LSA / LexRank / Luhn)
    summarizer = _get_sumy_summarizer(algorithm)
    rep_corpus = "\n".join([f"Item {idx}: {sent}" for idx, (_, sent) in enumerate(sec_summaries)])
    try:
        p_corp = PlaintextParser.from_string(rep_corpus, Tokenizer("english"))
        ranked_sents = summarizer(p_corp.document, target_count)
        chosen_indices = set()
        for rs in ranked_sents:
            idx_match = re.match(r'^Item\s+(\d+)\s*:', str(rs))
            if idx_match:
                chosen_indices.add(int(idx_match.group(1)))

        selected_secs = [sec_summaries[i] for i in range(len(sec_summaries)) if i in chosen_indices]
        if len(selected_secs) < target_count:
            for i, item in enumerate(sec_summaries):
                if i not in chosen_indices and len(selected_secs) < target_count:
                    selected_secs.append(item)
    except Exception:
        selected_secs = sec_summaries[:target_count]

    return selected_secs[:target_count]


# ----------------------------------------------------
# Key Concepts & Thematic Distillation
# ----------------------------------------------------
def _distill_section_concepts(selected_secs: List[Tuple[LegalSection, str]]) -> List[Dict[str, Any]]:
    """
    Extracts key legal concepts and themes from selected representative sections.
    Distills operative conduct, prohibited actions, subject matter, and key legal terms.
    """
    stopwords = {
        "whoever", "shall", "with", "which", "either", "description", "term", "extend",
        "punished", "imprisonment", "fine", "both", "section", "chapter", "person", "said",
        "such", "thereby", "causes", "commits", "doing", "benefit", "relative", "applicable",
        "years", "year", "rupees", "amount", "under", "this", "that", "these", "those",
        "from", "into", "upon", "have", "been", "being", "having", "other", "every", "also"
    }

    concepts = []
    for sec, sent in selected_secs:
        raw_title = sec.title.strip() if sec.title else ""
        clean_title = re.sub(r'[\(\)\[\]\d\.\,\:\;\–—\-]+', ' ', raw_title).strip()
        if len(clean_title.split()) > 7:
            clean_title = " ".join(clean_title.split()[:6])

        clean_sent = sent.strip()
        clean_sent = re.sub(r'CHAPTER\s+[IVXLCDM\d]+[^\n\.\:]{0,80}', '', clean_sent, flags=re.IGNORECASE).strip()
        clean_sent = re.sub(r'\d+\[([^\]]+)\]', r'\1', clean_sent)
        clean_sent = re.sub(r'\[\s*Vide\s+[^\]]+\]', '', clean_sent, flags=re.IGNORECASE)
        clean_sent = re.sub(r'^(?:Section\s+\d+[A-Z]?\s*[\:\.\–—\-]?\s*|\([a-z0-9]+\)\s*|[-–—]\s*)', '', clean_sent).strip()
        clean_sent = re.sub(r'\s+', ' ', clean_sent)

        # Retain grammatically complete operative sentences while condensing repetitive penalty formulas
        operative = clean_sent
        operative = re.sub(
            r',?\s*shall be punished with (?:imprisonment|fine|death|transportation|rigorous).*$',
            ' is punishable under statutory law.',
            operative,
            flags=re.IGNORECASE
        ).strip()
        operative = re.sub(
            r',?\s*is punishable with (?:imprisonment|fine|death).*$',
            ' is punishable under statutory law.',
            operative,
            flags=re.IGNORECASE
        ).strip()
        operative = re.sub(
            r',?\s*shall be liable to fine.*$',
            ' attracts statutory liability.',
            operative,
            flags=re.IGNORECASE
        ).strip()

        # Simplify verbose phrases into natural legal descriptions
        operative = re.sub(r'^(?:And\s+)?whoever\s+voluntarily\s+vitiates\b', 'Whoever voluntarily corrupts', operative, flags=re.I)
        operative = re.sub(r'\s+in\s+general\s+dwelling\s+or\s+carryi?\s*ng\s+on\s+business[^\.\;]{0,80}', ' in the neighbourhood or public ways', operative, flags=re.I)
        operative = re.sub(r'\s+on\s+any\s+event\s+or\s+contingency\s+relative[^\.\;]{0,100}', ' regarding unauthorized lottery drawings', operative, flags=re.I)
        operative = re.sub(r'\s+fixed\s+by\s+the\s+authority\s+of\s+a\s+public\s+servant[^\.\;]{0,80}', ' fixed by public authorities', operative, flags=re.I)

        if len(operative) < 15:
            operative = clean_sent
        if not operative.endswith('.'):
            operative += '.'

        # Extract substantive key terms
        all_text = f"{clean_title} {clean_sent}"
        words = re.findall(r'\b[a-zA-Z]{3,}\b', all_text.lower())
        key_terms = []
        seen = set()
        for w in words:
            if w not in stopwords and w not in seen:
                seen.add(w)
                key_terms.append(w)

        if sec.section_id and clean_title:
            theme = f"{sec.section_id} ({clean_title})"
        elif clean_title:
            theme = clean_title
        elif sec.section_id:
            theme = sec.section_id
        else:
            theme = "Statutory Provision"

        concepts.append({
            "sec_id": sec.section_id,
            "title": clean_title,
            "theme": theme,
            "operative": operative,
            "full_sent": clean_sent,
            "key_terms": key_terms[:8]
        })

    return concepts


# ----------------------------------------------------
# Structured Context Formulation for BART/T5
# ----------------------------------------------------
def _build_structured_synthesis_context(concepts: List[Dict[str, Any]], length: str = 'medium') -> str:
    """
    Constructs a structured, high-coverage context bridging key legal themes for BART/T5 Seq2Seq model.
    Presents distinct statutory subjects with meaningful, complete sentences to enable rich synthesis.
    """
    if not concepts:
        return ""

    provisions = []
    for c in concepts:
        theme = c.get("theme", "").strip()
        op = c.get("operative", "").strip().rstrip('.')
        if not op:
            continue
        if not op.endswith('.'):
            op += '.'
        if theme and not op.lower().startswith(theme.lower()):
            first_word = op.split()[0] if op.split() else ""
            if len(first_word) > 1 and first_word.istitle() and first_word not in {"Article", "Section", "Clause", "Chapter", "State", "High", "Supreme"}:
                op_flow = op[0].lower() + op[1:]
            else:
                op_flow = op
            provisions.append(f"Regarding {theme}, {op_flow}")
        else:
            provisions.append(op)

    prefix = "summarize: " if (model is not None and "t5" in getattr(model.config, "model_type", "").lower()) else ""
    header = "This legal document sets out critical statutory rules, obligations, and governing principles. "
    return prefix + header + " ".join(provisions)


# ----------------------------------------------------
# Extractive Summarization Functions (Sumy LSA / LexRank / Luhn)
# ----------------------------------------------------
def extractive_summarize_text(text: str, length: str = 'medium', algorithm: str = 'lsa') -> str:
    """
    Extractive summarization using Sumy library (LSA, LexRank, Luhn).
    Strictly controls output length based on Short/Medium/Long setting:
      - short: 3 top sections / key points (~60-90 words)
      - medium: 5 top sections / key points (~120-180 words)
      - long: 8 top sections / key points (~220-300 words)
    Preserves strict candidate isolation: candidate sentences belong strictly to their section.
    """
    cleaned = clean_legal_text(text)
    if not cleaned:
        return ""

    sentence_counts = {
        "short": 7,
        "medium": 14,
        "long": 22,
        "auto": 14
    }
    target_count = sentence_counts.get(length, 14)

    # Parse document structure
    sections = LegalDocumentParser.parse_document(cleaned)

    # Multi-section document: extract section-by-section and rank top sections
    if len(sections) > 1 and len(cleaned.split()) > 40:
        selected_secs = _extract_representative_sections(sections, target_count, algorithm)
        if not selected_secs:
            return ""

        from collections import OrderedDict
        sec_grouped = OrderedDict()
        for sec, sent in selected_secs:
            key = sec.section_id
            if sec.title:
                key += f" ({sec.title})"
            if key not in sec_grouped:
                sec_grouped[key] = []
            if sent not in sec_grouped[key]:
                sec_grouped[key].append(sent)

        formatted_blocks = []
        for header, sents in sec_grouped.items():
            formatted_blocks.append(f"{header}: {' '.join(sents)}")

        return "\n\n".join(formatted_blocks)

    # Single-section / narrative fallback
    summarizer = _get_sumy_summarizer(algorithm)
    parser = PlaintextParser.from_string(cleaned, Tokenizer("english"))
    summary_sentences = summarizer(parser.document, target_count + 6)
    filtered = [str(s).strip() for s in summary_sentences if _filter_candidate_sentence(str(s))]
    deduped = _deduplicate_sentences(filtered)[:target_count]

    return " ".join(deduped)


# ----------------------------------------------------
# Abstractive Summarization (BART / Seq2Seq Model)
# ----------------------------------------------------
def abstractive_summarize_text(text: str, length: str = 'medium') -> str:
    """
    Document-level abstractive summarization using Facebook BART / T5 Seq2Seq model.
    Implements the full document synthesis pipeline:
      Document -> section-aware extraction -> LSA/LexRank/Luhn -> selected representative sections
      -> extract key concepts/themes -> compact structured context -> BART/T5
      -> semantic coverage validation -> final summary.
    
    The Short/Medium/Long setting controls the representative section scope:
      - short: 3 sections (~50-80 words final summary)
      - medium: 5 sections (~110-150 words final summary)
      - long: 8 sections (~180-250 words final summary)
    """
    _load_models()

    if not abstractive_summarizer:
        print("Using extractive summarization as fallback due to PyTorch unavailability")
        return extractive_summarize_text(text, length, 'lsa')

    num_clusters = 2 if length == 'short' else (4 if length == 'long' else 3)
    target_sec_counts = {
        "short": 7,
        "medium": 14,
        "long": 22,
        "auto": 14
    }
    target_sec_count = target_sec_counts.get(length, 14)

    cleaned = clean_legal_text(text)
    if not cleaned:
        return ""

    word_count = len(cleaned.split())

    # Direct single-pass generation for compact short documents (<= 250 words)
    if word_count <= 250:
        try:
            import torch
            inference_ctx = torch.inference_mode if hasattr(torch, 'inference_mode') else torch.no_grad
            prefix = "summarize: " if (model is not None and "t5" in getattr(model.config, "model_type", "").lower()) else ""
            with inference_ctx():
                out = abstractive_summarizer(
                    prefix + cleaned,
                    max_length=240,
                    min_length=120,
                    do_sample=False,
                    num_beams=2
                )
            if isinstance(out, list) and len(out) > 0:
                raw_summary = out[0]["summary_text"].strip()
            elif isinstance(out, str):
                raw_summary = out.strip()
            else:
                raw_summary = ""

            final_summary = _clean_abstractive_repetition(raw_summary)
            final_summary = re.sub(r'^[\s\%\-\*\–—\:\;]+', '', final_summary).strip()
            if '.' in final_summary:
                final_summary = final_summary[:final_summary.rfind('.') + 1].strip()
            elif final_summary:
                final_summary = final_summary.strip() + '.'
            return final_summary
        except Exception as e:
            print(f"Direct generation notice: {e}")

    # 1. Multi-section document: Extract representative sections via high-speed candidate ranking
    sections = LegalDocumentParser.parse_document(cleaned)
    selected_secs = _extract_representative_sections(sections, target_sec_count, algorithm='lsa')

    if not selected_secs:
        chunks = chunk_text(cleaned, max_tokens=380)
        paras = []
        prefix = "summarize: " if (model is not None and "t5" in getattr(model.config, "model_type", "").lower()) else ""
        for chunk in chunks[:num_clusters]:
            try:
                import torch
                inference_ctx = torch.inference_mode if hasattr(torch, 'inference_mode') else torch.no_grad
                with inference_ctx():
                    out = abstractive_summarizer(
                        prefix + chunk,
                        max_length=200,
                        min_length=75,
                        do_sample=False,
                        num_beams=2
                    )
                if isinstance(out, list) and len(out) > 0:
                    p = out[0]["summary_text"].strip()
                elif isinstance(out, str):
                    p = out.strip()
                else:
                    p = ""
                p = _clean_abstractive_repetition(p)
                if '.' in p:
                    p = p[:p.rfind('.') + 1].strip()
                if p:
                    paras.append(p)
            except Exception:
                pass
        return "\n\n".join(paras) if paras else extractive_summarize_text(cleaned, length, 'lsa')

    # 2. Extract key concepts & themes across selected sections
    concepts = _distill_section_concepts(selected_secs)
    if not concepts:
        return extractive_summarize_text(cleaned, length, 'lsa')

    # 3. Multi-cluster in-depth synthesis
    if len(concepts) <= num_clusters:
        clusters = [[c] for c in concepts]
    else:
        chunk_size = max(1, len(concepts) // num_clusters)
        clusters = [concepts[i*chunk_size : (i+1)*chunk_size if i < num_clusters - 1 else len(concepts)] for i in range(num_clusters)]

    generated_paras = []
    for cluster in clusters:
        if not cluster:
            continue
        c_ctx = _build_structured_synthesis_context(cluster, length)
        p_text = ""
        try:
            import torch
            inference_ctx = torch.inference_mode if hasattr(torch, 'inference_mode') else torch.no_grad
            with inference_ctx():
                out = abstractive_summarizer(
                    c_ctx,
                    max_length=220,
                    min_length=75,
                    do_sample=False,
                    num_beams=2
                )
            if isinstance(out, list) and len(out) > 0:
                p_text = out[0]["summary_text"].strip()
            elif isinstance(out, str):
                p_text = out.strip()
        except Exception as e:
            print(f"Abstractive generation cluster notice: {e}")
            p_text = ""

        p_clean = _clean_abstractive_repetition(p_text)
        p_clean = re.sub(r'^[\s\%\-\*\–—\:\;]+', '', p_clean).strip()
        if '.' in p_clean:
            p_clean = p_clean[:p_clean.rfind('.') + 1].strip()
        elif p_clean:
            p_clean = p_clean.strip() + '.'

        # Semantic coverage check per cluster
        c_cov_passed = True
        if cluster and p_clean:
            cov_res = SummaryValidator.check_concept_coverage(
                summary=p_clean,
                source_text=cleaned,
                key_concepts=cluster
            )
            if cov_res["score"] < 0.35:
                c_cov_passed = False
        else:
            c_cov_passed = False

        if not c_cov_passed or not p_clean:
            cluster_sents = []
            for c in cluster:
                t = c.get("theme", "").strip()
                op = c.get("operative", "").strip().rstrip('.')
                if not op:
                    continue
                if not op.endswith('.'):
                    op += '.'
                if t and not op.lower().startswith(t.lower()):
                    first_word = op.split()[0] if op.split() else ""
                    if len(first_word) > 1 and first_word.istitle() and first_word not in {"Article", "Section", "Clause", "Chapter", "State", "High", "Supreme"}:
                        op_flow = op[0].lower() + op[1:]
                    else:
                        op_flow = op
                    cluster_sents.append(f"Regarding {t}, the provisions specify that {op_flow}")
                else:
                    cluster_sents.append(op)
            p_clean = " ".join(cluster_sents)

        if p_clean:
            generated_paras.append(p_clean)

    if generated_paras:
        return "\n\n".join(generated_paras)

    fallback_sents = [
        "This legal document synthesizes statutory principles, obligations, and liabilities across key operative domains."
    ]
    for c in concepts:
        t = c.get("theme", "").strip()
        op = c.get("operative", "").strip().rstrip('.')
        if not op:
            continue
        if not op.endswith('.'):
            op += '.'
        fallback_sents.append(f"Regarding {t}, {op}")
    return " ".join(fallback_sents)


# ----------------------------------------------------
# High-Speed Dual Summarization Pipeline (Single-Pass)
# ----------------------------------------------------
def generate_dual_summaries(
    text: str,
    length: str = 'medium',
    algorithm: str = 'lsa'
) -> Tuple[str, str, Dict[str, Any]]:
    """
    High-performance single-pass generator that parses document structure ONCE,
    extracts representative candidate sections ONCE, and generates BOTH
    the abstractive and extractive summaries with high speed and zero duplication.
    Returns: (abstractive_summary, extractive_summary, validation_dict)
    """
    _load_models()
    cleaned = clean_legal_text(text)
    if not cleaned:
        return "", "", {}

    sentence_counts = {
        "short": 7,
        "medium": 14,
        "long": 22,
        "auto": 14
    }
    target_count = sentence_counts.get(length, 14)
    word_count = len(cleaned.split())

    # Multi-section document: single-pass shared extraction
    sections = LegalDocumentParser.parse_document(cleaned)
    if len(sections) > 1 and word_count > 40:
        # Step 1: Single-pass representative section extraction
        selected_secs = _extract_representative_sections(sections, target_count, algorithm)

        # Step 2: Build Extractive Summary directly from representative sections (grouped by section)
        from collections import OrderedDict
        sec_grouped = OrderedDict()
        for sec, sent in selected_secs:
            key = sec.section_id
            if sec.title:
                key += f" ({sec.title})"
            if key not in sec_grouped:
                sec_grouped[key] = []
            if sent not in sec_grouped[key]:
                sec_grouped[key].append(sent)

        formatted_blocks = []
        for header, sents in sec_grouped.items():
            formatted_blocks.append(f"{header}: {' '.join(sents)}")
        extractive_summary = "\n\n".join(formatted_blocks)

        # Step 3: Build Abstractive Summary with multi-cluster in-depth synthesis (~300-500 words)
        concepts = _distill_section_concepts(selected_secs)

        num_clusters = 2 if length == 'short' else (4 if length == 'long' else 3)
        if len(concepts) <= num_clusters:
            clusters = [[c] for c in concepts]
        else:
            chunk_size = max(1, len(concepts) // num_clusters)
            clusters = [concepts[i*chunk_size : (i+1)*chunk_size if i < num_clusters - 1 else len(concepts)] for i in range(num_clusters)]

        generated_paras = []
        if abstractive_summarizer:
            for cluster in clusters:
                if not cluster:
                    continue
                c_ctx = _build_structured_synthesis_context(cluster, length)
                p_text = ""
                try:
                    import torch
                    inference_ctx = torch.inference_mode if hasattr(torch, 'inference_mode') else torch.no_grad
                    with inference_ctx():
                        out = abstractive_summarizer(
                            c_ctx,
                            max_length=220,
                            min_length=75,
                            do_sample=False,
                            num_beams=2
                        )
                        if isinstance(out, list) and len(out) > 0:
                            p_text = out[0]["summary_text"].strip()
                        elif isinstance(out, str):
                            p_text = out.strip()
                except Exception as e:
                    print(f"Abstractive generation cluster notice: {e}")
                    p_text = ""

                p_clean = _clean_abstractive_repetition(p_text)
                p_clean = re.sub(r'^[\s\%\-\*\–—\:\;]+', '', p_clean).strip()
                if '.' in p_clean:
                    p_clean = p_clean[:p_clean.rfind('.') + 1].strip()
                elif p_clean:
                    p_clean = p_clean.strip() + '.'

                # Semantic coverage check per cluster
                c_cov_passed = True
                if cluster and p_clean:
                    cov_res = SummaryValidator.check_concept_coverage(
                        summary=p_clean,
                        source_text=cleaned,
                        key_concepts=cluster
                    )
                    if cov_res["score"] < 0.35:
                        c_cov_passed = False
                else:
                    c_cov_passed = False

                if not c_cov_passed or not p_clean:
                    cluster_sents = []
                    for c in cluster:
                        t = c.get("theme", "").strip()
                        op = c.get("operative", "").strip().rstrip('.')
                        if not op:
                            continue
                        if not op.endswith('.'):
                            op += '.'
                        if t and not op.lower().startswith(t.lower()):
                            first_word = op.split()[0] if op.split() else ""
                            if len(first_word) > 1 and first_word.istitle() and first_word not in {"Article", "Section", "Clause", "Chapter", "State", "High", "Supreme"}:
                                op_flow = op[0].lower() + op[1:]
                            else:
                                op_flow = op
                            cluster_sents.append(f"Regarding {t}, the provisions specify that {op_flow}")
                        else:
                            cluster_sents.append(op)
                    p_clean = " ".join(cluster_sents)

                if p_clean:
                    generated_paras.append(p_clean)

        if generated_paras:
            abstractive_summary = "\n\n".join(generated_paras)
        else:
            fallback_sents = [
                "This legal document synthesizes statutory principles, obligations, and liabilities across key operative domains."
            ]
            for c in concepts:
                t = c.get("theme", "").strip()
                op = c.get("operative", "").strip().rstrip('.')
                if not op:
                    continue
                if not op.endswith('.'):
                    op += '.'
                fallback_sents.append(f"Regarding {t}, {op}")
            abstractive_summary = " ".join(fallback_sents)

        # Step 4: Validate quality across 7 dimensions
        validation = validate_summary_quality(
            summary=abstractive_summary,
            source_text=cleaned,
            extractive_summary=extractive_summary,
            abstractive_summary=abstractive_summary,
            key_concepts=concepts
        )

        return abstractive_summary, extractive_summary, validation

    else:
        # Single-section / short narrative document
        extractive_summary = extractive_summarize_text(cleaned, length, algorithm)
        abstractive_summary = abstractive_summarize_text(cleaned, length)
        validation = validate_summary_quality(
            summary=abstractive_summary,
            source_text=cleaned,
            extractive_summary=extractive_summary,
            abstractive_summary=abstractive_summary
        )
        return abstractive_summary, extractive_summary, validation


def _clean_abstractive_repetition(text: str) -> str:
    """Removes looping sentences, repeated phrases, and trailing incomplete sentences."""
    if not text:
        return ""

    # Remove repeated contiguous phrases
    text = re.sub(r'(\b[a-zA-Z\(\)\-]{3,}(?:\s+[a-zA-Z\(\)\-]{3,}){1,4}\b)(?:\s+\1)+', r'\1', text, flags=re.IGNORECASE)
    # Remove single repeating words
    text = re.sub(r'\b([a-zA-Z]{4,})\s+\1\b', r'\1', text, flags=re.IGNORECASE)

    sentences = [s.strip() for s in re.split(r'(?<=[\.\?\!])\s+', text) if s.strip()]
    unique_sents = []
    seen = set()

    for s in sentences:
        normalized = re.sub(r'\s+', ' ', s.lower().strip())
        if normalized not in seen and len(normalized) > 10:
            seen.add(normalized)
            unique_sents.append(s)

    # Filter out incomplete dangling trailing sentence fragments
    if unique_sents:
        last = unique_sents[-1].strip()
        last_clean = re.sub(r'[\.\?\!\;\:]+', '', last).strip().lower()
        dangling_endings = ("refers", "provides", "states", "under", "and", "or", "also", "with", "such as", "including", "to")
        if len(last_clean.split()) < 5 and any(last_clean.endswith(d) for d in dangling_endings):
            unique_sents.pop()

    cleaned = " ".join(unique_sents)
    return cleaned


# ----------------------------------------------------
# Section-Level and Chapter-Level Summarization
# ----------------------------------------------------
def summarize_section(
    text_or_path: str,
    section_id: str,
    length: str = 'medium',
    method: str = 'abstractive',
    algorithm: str = 'lsa'
) -> str:
    """
    Summarizes strictly a single legal section and its child elements
    (body text, explanations, exceptions, illustrations, provisos).
    """
    if os.path.exists(text_or_path):
        text = extract_text(text_or_path)
    else:
        text = text_or_path

    cleaned = clean_legal_text(text)
    sections = LegalDocumentParser.parse_document(cleaned)
    target_sec = get_section_by_id(sections, section_id)

    if not target_sec:
        sec_num_match = re.search(r'\d+[A-Z]?', section_id)
        if sec_num_match:
            sec_num = sec_num_match.group(0)
            pattern = re.compile(rf'(?:SECTION|Section)?\s*{sec_num}\b[\.:—–-](.*?)(?=(?:\n\s*(?:SECTION|Section)?\s*\d{{1,4}}[A-Z]?\b|\Z))', re.DOTALL | re.I)
            match = pattern.search(cleaned)
            if match:
                sec_content = match.group(0).strip()
                return summarize_text(sec_content, length, method, algorithm)
        return f"Section {section_id} not found in the document."

    sec_full_content = target_sec.get_full_content(include_metadata=True)
    return summarize_text(sec_full_content, length, method, algorithm)


def summarize_chapter(
    text_or_path: str,
    chapter_id: str,
    length: str = 'medium',
    method: str = 'abstractive',
    algorithm: str = 'lsa'
) -> str:
    """
    Summarizes strictly the sections belonging to the specified chapter/part.
    """
    if os.path.exists(text_or_path):
        text = extract_text(text_or_path)
    else:
        text = text_or_path

    cleaned = clean_legal_text(text)
    sections = LegalDocumentParser.parse_document(cleaned)
    matched_sections = filter_sections_by_chapter(sections, chapter_id)

    if not matched_sections:
        return f"Chapter {chapter_id} not found in the document."

    chapter_text = "\n\n".join([s.get_full_content(include_metadata=True) for s in matched_sections])
    return summarize_text(chapter_text, length, method, algorithm)


# ----------------------------------------------------
# Main Summarization Function (Wrapper)
# ----------------------------------------------------
def summarize_text(text: str, length: str = 'medium', method: str = 'abstractive', algorithm: str = 'lsa') -> str:
    """
    Main function to handle both extractive and abstractive summarization.
    
    Parameters:
    - text: Input text to summarize
    - length: 'short', 'medium', 'long', 'auto'
    - method: 'abstractive' or 'extractive'
    - algorithm: 'lsa', 'lexrank', 'luhn' (for extractive)
    """
    if method == 'extractive':
        return extractive_summarize_text(text, length, algorithm)
    else:
        return abstractive_summarize_text(text, length)


# ----------------------------------------------------
# Summary Validation Function
# ----------------------------------------------------
def validate_summary_quality(
    summary: str,
    source_text: str,
    extractive_summary: Optional[str] = None,
    abstractive_summary: Optional[str] = None,
    key_concepts: Optional[List[Dict[str, Any]]] = None
) -> Dict[str, Any]:
    """Validates summary quality across 7 key metrics using SummaryValidator."""
    return SummaryValidator.validate_full_summary(
        summary=summary,
        source_text=source_text,
        extractive_summary=extractive_summary,
        abstractive_summary=abstractive_summary,
        key_concepts=key_concepts
    )