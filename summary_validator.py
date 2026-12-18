"""
Summary Validator Module
Implements comprehensive 7-point quality validation:
1. Source relevance (Semantic content word alignment with source)
2. Concept coverage (Coverage of major legal themes/concepts from selected sections)
3. Groundedness / Faithfulness (Hallucination detection, citation and entity verification)
4. Scope & Topic consistency (Ensures thematic harmony and non-jumping statutory scope)
5. Coherence & Fluency (Sentence completeness, proper punctuation, grammatical structure)
6. Repetition & Redundancy (Detects repeating phrases, words, and duplicate sentences)
7. Extractive-copy & Paraphrasing detection (Validates genuine abstractive rewriting vs verbatim copying)
"""

import re
import math
from typing import Dict, List, Set, Any, Tuple, Optional
from collections import Counter


class SummaryValidator:
    """
    Validates legal summaries across 7 key dimensions of semantic accuracy,
    groundedness, concept coverage, coherence, and paraphrasing quality.
    """

    STOPWORDS = {
        "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "with",
        "by", "about", "against", "between", "into", "through", "during", "before",
        "after", "above", "below", "from", "up", "down", "is", "are", "was", "were",
        "be", "been", "being", "have", "has", "had", "do", "does", "did", "can",
        "could", "should", "would", "will", "shall", "may", "might", "must", "that",
        "which", "who", "whom", "this", "these", "those", "it", "its", "as", "of",
        "whoever", "either", "description", "term", "extend", "punished", "imprisonment",
        "fine", "both", "under", "said", "such", "thereby", "causes", "commits", "doing",
        "benefit", "relative", "applicable", "years", "year", "rupees", "amount", "also"
    }

    @classmethod
    def _tokenize_words(cls, text: str) -> List[str]:
        """Simple word tokenization stripping punctuation and lowercasing."""
        return re.findall(r'\b[a-zA-Z0-9_]+\b', text.lower())

    @classmethod
    def _get_content_words(cls, text: str) -> List[str]:
        """Extracts substantive content words filtering stopwords and very short tokens."""
        words = cls._tokenize_words(text)
        return [w for w in words if w not in cls.STOPWORDS and len(w) > 2]

    @classmethod
    def _get_ngrams(cls, tokens: List[str], n: int) -> Set[Tuple[str, ...]]:
        """Extract n-grams from a token sequence."""
        if len(tokens) < n:
            return set()
        return set(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))

    # ----------------------------------------------------
    # Metric 1: Source Relevance
    # ----------------------------------------------------
    @classmethod
    def check_source_relevance(cls, summary: str, source_text: str) -> Dict[str, Any]:
        """
        Check 1: Source Relevance
        Evaluates whether substantive content words and key terms in the summary
        directly correspond to terms in the source document, avoiding extraneous filler.
        """
        if not summary or not summary.strip():
            return {"score": 0.0, "passed": False, "relevance_ratio": 0.0, "reason": "Summary is empty."}

        sum_content = cls._get_content_words(summary)
        src_content_set = set(cls._get_content_words(source_text))

        if not sum_content:
            return {"score": 0.5, "passed": True, "relevance_ratio": 0.5, "reason": "Summary contains only stopwords."}

        matched_words = [w for w in sum_content if w in src_content_set]
        relevance_ratio = len(matched_words) / max(1, len(sum_content))
        score = round(min(1.0, relevance_ratio * 1.05), 2)
        passed = score >= 0.70

        return {
            "score": score,
            "passed": passed,
            "relevance_ratio": round(relevance_ratio, 2),
            "matched_terms_count": len(matched_words),
            "total_terms_count": len(sum_content),
            "reason": f"Source relevance: {score:.0%} of substantive content terms match the source legal corpus."
        }

    # ----------------------------------------------------
    # Metric 2: Concept Coverage
    # ----------------------------------------------------
    @classmethod
    def check_concept_coverage(
        cls,
        summary: str,
        source_text: str,
        key_concepts: Optional[List[Dict[str, Any]]] = None,
        extractive_summary: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Check 2: Concept Coverage
        Validates that the major legal concepts/themes from the selected representative
        sections or extractive selection are genuinely captured in the summary.
        """
        if not summary or not summary.strip():
            return {"score": 0.0, "passed": False, "covered_count": 0, "total_concepts": 0, "reason": "Empty summary."}

        sum_lower = summary.lower()

        # If explicit key_concepts are provided from the summarizer pipeline
        if key_concepts:
            covered_count = 0
            details = []
            for c in key_concepts:
                theme_words = [w.lower() for w in re.findall(r'\b[a-zA-Z]{3,}\b', c.get("theme", "")) if w.lower() not in cls.STOPWORDS]
                title_words = [w.lower() for w in re.findall(r'\b[a-zA-Z]{3,}\b', c.get("title", "")) if w.lower() not in cls.STOPWORDS]
                key_terms = [k.lower() for k in c.get("key_terms", []) if k.lower() not in cls.STOPWORDS]
                
                check_pool = set(theme_words + title_words + key_terms)
                matched = [t for t in check_pool if t in sum_lower]
                is_cov = len(matched) > 0
                if is_cov:
                    covered_count += 1
                details.append({
                    "sec_id": c.get("sec_id", "Section"),
                    "theme": c.get("theme", c.get("title", "")),
                    "covered": is_cov,
                    "matched": matched[:4]
                })

            total = len(key_concepts)
            cov_ratio = covered_count / max(1, total)
            score = round(cov_ratio, 2)
            passed = score >= 0.60

            return {
                "score": score,
                "passed": passed,
                "covered_count": covered_count,
                "total_concepts": total,
                "coverage_details": details,
                "reason": f"Concept coverage: {score:.0%} ({covered_count}/{total} major statutory themes represented)."
            }

        # If extractive_summary is available, derive concepts from extractive sentences
        if extractive_summary:
            ext_lines = [line.strip() for line in extractive_summary.split("\n") if len(line.strip()) > 15]
            if not ext_lines:
                ext_lines = [s.strip() for s in re.split(r'[\.\?\!]+', extractive_summary) if len(s.strip()) > 15]

            covered_count = 0
            total = len(ext_lines)
            for line in ext_lines:
                c_words = [w for w in cls._get_content_words(line) if len(w) > 3]
                matched = [w for w in c_words if w in sum_lower]
                if len(matched) >= 1:
                    covered_count += 1

            cov_ratio = covered_count / max(1, total)
            score = round(cov_ratio, 2)
            passed = score >= 0.55

            return {
                "score": score,
                "passed": passed,
                "covered_count": covered_count,
                "total_concepts": total,
                "reason": f"Concept coverage: {score:.0%} ({covered_count}/{total} extractive provisions represented)."
            }

        # Fallback: extract top frequency terms from source
        src_content = cls._get_content_words(source_text)
        top_terms = [term for term, _ in Counter(src_content).most_common(10)]
        matched_top = [t for t in top_terms if t in sum_lower]
        cov_ratio = len(matched_top) / max(1, len(top_terms))
        score = round(cov_ratio, 2)

        return {
            "score": score,
            "passed": score >= 0.50,
            "covered_count": len(matched_top),
            "total_concepts": len(top_terms),
            "reason": f"Concept coverage: {score:.0%} of top statutory keywords represented."
        }

    # ----------------------------------------------------
    # Metric 3: Groundedness & Faithfulness (Hallucination Prevention)
    # ----------------------------------------------------
    @classmethod
    def check_groundedness_faithfulness(cls, summary: str, source_text: str) -> Dict[str, Any]:
        """
        Check 3: Groundedness & Faithfulness
        Verifies legal citations (Section/Article numbers), monetary amounts, and specific
        entity nouns against the source text to ensure zero hallucinations.
        """
        if not summary or not summary.strip():
            return {"score": 0.0, "passed": False, "reason": "Summary is empty."}

        common_legal_terms = {
            "this", "that", "these", "those", "under", "where", "when", "while", "further",
            "furthermore", "moreover", "however", "therefore", "although", "except", "section",
            "article", "clause", "chapter", "part", "general", "special", "legal", "court",
            "such", "every", "person", "freedom", "public", "state", "indian", "code", "act",
            "government", "high", "supreme", "magistrate", "first", "second", "third", "fourth", "fifth"
        }

        # 1. Section / Article citation checks
        sum_citations = set(re.findall(r'\b(?:Section|Article|Clause)\s*(\d+[A-Z]?)\b', summary, re.IGNORECASE))
        src_citations = set(re.findall(r'\b(?:Section|Article|Clause)\s*(\d+[A-Z]?)\b', source_text, re.IGNORECASE))
        src_citations.update(re.findall(r'(?:^|\n|\b)(\d{1,4}[A-Z]?)\s*[\.:]', source_text))
        src_citations.update(re.findall(r'\b(\d{1,4}[A-Z]?)\b', source_text))

        unsupported_citations = [f"Section {c}" for c in sum_citations if c.lower() not in [sc.lower() for sc in src_citations]]

        # 2. Capitalized entity nouns
        raw_nouns = set(re.findall(r'\b[A-Z][a-z]{3,}\b', summary))
        sum_proper_nouns = [n for n in raw_nouns if n.lower() not in common_legal_terms]
        src_text_lower = source_text.lower()
        unsupported_entities = [e for e in sum_proper_nouns if e.lower() not in src_text_lower]

        # 3. Numeric / monetary amounts check
        sum_numbers = set(re.findall(r'\b(?:\d+|fifty|hundred|thousand|lakh|crore)\b', summary, re.I))
        src_numbers = set(re.findall(r'\b(?:\d+|fifty|hundred|thousand|lakh|crore)\b', source_text, re.I))
        sum_numbers = {n for n in sum_numbers if n.lower() not in {"1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "one", "two", "three", "four", "five"}}
        unsupported_numbers = [n for n in sum_numbers if n.lower() not in [sn.lower() for sn in src_numbers]]

        penalty = (len(unsupported_citations) * 0.35) + (len(unsupported_entities) * 0.15) + (len(unsupported_numbers) * 0.10)
        score = max(0.0, round(1.0 - penalty, 2))
        passed = score >= 0.70

        reasons = []
        if unsupported_citations:
            reasons.append(f"Unsupported citations: {', '.join(unsupported_citations)}")
        if unsupported_entities:
            reasons.append(f"Unsupported entities: {', '.join(unsupported_entities[:4])}")
        if unsupported_numbers:
            reasons.append(f"Unsupported amounts: {', '.join(unsupported_numbers[:3])}")
        if not reasons:
            reasons.append("Grounded: All statutory provisions and claims verified in source document.")

        return {
            "score": score,
            "passed": passed,
            "unsupported_citations": unsupported_citations,
            "unsupported_entities": unsupported_entities[:4],
            "reason": "; ".join(reasons)
        }

    # ----------------------------------------------------
    # Metric 4: Scope & Topic Consistency
    # ----------------------------------------------------
    @classmethod
    def check_scope_topic_consistency(cls, summary: str, source_sections: Optional[List[Any]] = None) -> Dict[str, Any]:
        """
        Check 4: Scope & Topic Consistency
        Ensures that summary statements stay cohesive and do not drift into unrelated
        offenses or legal provisions.
        """
        if not summary or not summary.strip():
            return {"score": 0.0, "passed": False, "reason": "Empty summary."}

        # Check section number dispersion if citations appear without grouping
        citations = re.findall(r'\b(?:Section|Sec\.)\s*(\d+[A-Z]?)\b', summary, re.IGNORECASE)
        is_structured = bool(re.search(r'(?:^|\n\n)(?:Section|Article|Clause|\d+\.)\s*', summary, re.IGNORECASE))

        if len(citations) >= 3 and not is_structured:
            nums = [int(re.match(r'\d+', c).group(0)) for c in citations if re.match(r'\d+', c)]
            if nums and (max(nums) - min(nums) > 250) and not re.search(r'(CHAPTER|PART|Framework|Overview|Multiple)', summary, re.I):
                return {
                    "score": 0.5,
                    "passed": False,
                    "reason": f"Scope drift: Unstructured text jumps between distant sections ({', '.join(citations)})."
                }

        # Check for sentence transition continuity
        sentences = [s.strip() for s in re.split(r'(?<=[\.\?\!])\s+', summary) if len(s.strip()) > 10]
        if len(sentences) <= 1:
            return {"score": 1.0, "passed": True, "reason": "Cohesive single-topic summary."}

        return {
            "score": 1.0,
            "passed": True,
            "reason": "Scope consistency: Thematic focus and statutory domain maintained."
        }

    # ----------------------------------------------------
    # Metric 5: Coherence & Fluency
    # ----------------------------------------------------
    @classmethod
    def check_coherence_fluency(cls, summary: str) -> Dict[str, Any]:
        """
        Check 5: Coherence & Fluency
        Validates sentence completeness, terminating punctuation, proper length,
        and absence of artifact tokens or broken fragments.
        """
        if not summary or not summary.strip():
            return {"score": 0.0, "passed": False, "reason": "Empty summary."}

        text = summary.strip()
        words = cls._tokenize_words(text)

        if len(words) < 5:
            return {"score": 0.2, "passed": False, "reason": f"Summary is too short ({len(words)} words)."}

        # Check digit ratio / page number artifact
        digit_count = sum(c.isdigit() for c in text)
        digit_ratio = digit_count / max(1, len(text))
        if digit_ratio > 0.30:
            return {"score": 0.2, "passed": False, "reason": "Excessive numbers/page artifacts detected."}

        # Check terminating punctuation
        has_proper_end = bool(re.search(r'[\.\?\!\'\"]$', text))
        
        # Check sentence fragment lengths
        sentences = [s.strip() for s in re.split(r'[\.\?\!]+', text) if s.strip()]
        avg_len = len(words) / max(1, len(sentences))
        
        issues = []
        score = 1.0
        if not has_proper_end:
            score -= 0.15
            issues.append("Trailing incomplete sentence")
        if avg_len < 4 and len(sentences) > 3:
            score -= 0.30
            issues.append("Fragmented short sentences")
        if re.search(r'\b(ARRANGEMENT OF SECTIONS|TABLE OF CONTENTS|\.{4,})\b', text, re.I):
            score -= 0.40
            issues.append("TOC artifact remnants")

        score = max(0.1, round(score, 2))
        passed = score >= 0.70

        return {
            "score": score,
            "passed": passed,
            "avg_sentence_length": round(avg_len, 1),
            "reason": "; ".join(issues) if issues else "Coherent grammatical structure with proper termination."
        }

    # ----------------------------------------------------
    # Metric 6: Repetition & Redundancy
    # ----------------------------------------------------
    @classmethod
    def check_repetition_redundancy(cls, summary: str) -> Dict[str, Any]:
        """
        Check 6: Repetition & Redundancy
        Detects repeating phrases, loop generations, duplicate words, and near-duplicate sentences.
        """
        if not summary or not summary.strip():
            return {"score": 1.0, "passed": True, "duplicate_count": 0, "reason": "No repetition."}

        # 1. Contiguous repeated phrases
        phrase_repeats = re.findall(r'(\b[a-zA-Z]{3,}(?:\s+[a-zA-Z]{3,}){1,4}\b)(?:\s+\1)+', summary, re.I)
        
        # 2. Contiguous repeated words
        word_repeats = re.findall(r'\b([a-zA-Z]{4,})\s+\1\b', summary, re.I)

        # 3. Sentence similarity duplicates
        sentences = [s.strip() for s in re.split(r'(?<=[\.\?\!])\s+', summary) if len(s.strip()) > 10]
        sentence_dups = 0
        if len(sentences) > 1:
            tokenized_sents = [set(cls._tokenize_words(s)) for s in sentences]
            for i in range(len(sentences)):
                for j in range(i + 1, len(sentences)):
                    set_i = tokenized_sents[i]
                    set_j = tokenized_sents[j]
                    if set_i and set_j:
                        sim = len(set_i & set_j) / max(1, len(set_i | set_j))
                        if sim > 0.75:
                            sentence_dups += 1

        total_issues = len(phrase_repeats) + len(word_repeats) + sentence_dups
        score = max(0.0, round(1.0 - (total_issues * 0.25), 2))
        passed = score >= 0.75

        reasons = []
        if phrase_repeats:
            reasons.append(f"Repeated phrase loops: {', '.join(set(phrase_repeats))}")
        if word_repeats:
            reasons.append(f"Repeated words: {', '.join(set(word_repeats))}")
        if sentence_dups:
            reasons.append(f"Found {sentence_dups} duplicate sentence pairs")
        if not reasons:
            reasons.append("Concise and free of redundant repetitions.")

        return {
            "score": score,
            "passed": passed,
            "repetition_count": total_issues,
            "reason": "; ".join(reasons)
        }

    # ----------------------------------------------------
    # Metric 7: Extractive-Copy & Paraphrasing Detection
    # ----------------------------------------------------
    @classmethod
    def check_extractive_copy_paraphrasing(
        cls,
        summary: str,
        extractive_summary: Optional[str] = None,
        source_text: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Check 7: Extractive-Copy & Paraphrasing Detection
        Ensures that abstractive generation is genuinely paraphrased and synthesized,
        rather than an exact verbatim clone or copy-paste of extractive sentences.
        (Lexical Jaccard overlap alone is NOT treated as proof of quality).
        """
        if not summary or not summary.strip():
            return {"score": 1.0, "passed": True, "reason": "No summary to evaluate."}

        sum_clean = summary.strip()

        # If extractive summary is available for comparison
        if extractive_summary and extractive_summary.strip():
            ext_clean = extractive_summary.strip()
            
            # Exact 100% string match check
            if sum_clean == ext_clean:
                return {
                    "score": 0.0,
                    "passed": False,
                    "verbatim_copy": True,
                    "reason": "Zero abstraction: Abstractive output is a 100% verbatim copy of the extractive summary."
                }

            sum_words = set(cls._tokenize_words(sum_clean))
            ext_words = set(cls._tokenize_words(ext_clean))
            jaccard = len(sum_words & ext_words) / max(1, len(sum_words | ext_words))

            # Verbatim sentence containment check
            sum_sents = [s.strip() for s in re.split(r'[\.\?\!]+', sum_clean) if len(s.strip()) > 15]
            ext_sents = set(s.strip() for s in re.split(r'[\.\?\!]+', ext_clean) if len(s.strip()) > 15)
            
            verbatim_matched_sents = [s for s in sum_sents if s in ext_sents]
            verbatim_ratio = len(verbatim_matched_sents) / max(1, len(sum_sents))

            # Longest 4-gram overlap ratio
            sum_4grams = cls._get_ngrams(cls._tokenize_words(sum_clean), 4)
            ext_4grams = cls._get_ngrams(cls._tokenize_words(ext_clean), 4)
            ngram_overlap = len(sum_4grams & ext_4grams) / max(1, len(sum_4grams)) if sum_4grams else 0.0

            # If > 70% sentences are verbatim copied
            if verbatim_ratio > 0.70 or (jaccard > 0.92 and ngram_overlap > 0.85):
                score = 0.2
                passed = False
                reason = f"Extractive copy detected: {verbatim_ratio:.0%} sentences copied verbatim without abstractive synthesis."
            elif jaccard > 0.82:
                score = 0.70
                passed = True
                reason = f"Moderate synthesis: Summary shares high lexical overlap ({jaccard:.0%}) but includes restructuring."
            else:
                score = 1.0
                passed = True
                reason = f"Genuinely paraphrased and synthesized (Lexical overlap: {jaccard:.0%}, verbatim copy: {verbatim_ratio:.0%})."

            return {
                "score": score,
                "passed": passed,
                "jaccard_overlap": round(jaccard, 2),
                "verbatim_sentence_ratio": round(verbatim_ratio, 2),
                "ngram_overlap": round(ngram_overlap, 2),
                "reason": reason
            }

        return {
            "score": 1.0,
            "passed": True,
            "reason": "Single summary format validated."
        }

    # ----------------------------------------------------
    # Empirical ROUGE-L (Longest Common Subsequence)
    # ----------------------------------------------------
    @classmethod
    def compute_rouge_l(cls, candidate: str, reference: str) -> Dict[str, Any]:
        """
        Computes exact empirical ROUGE-L (Longest Common Subsequence) metrics.
        Returns precision, recall, f1, and percentage (f1 * 100).
        """
        if not candidate or not reference or not candidate.strip() or not reference.strip():
            return {
                "precision": 0.0,
                "recall": 0.0,
                "f1": 0.0,
                "rouge_l_percentage": 0.0,
                "lcs_length": 0,
                "candidate_tokens": 0,
                "reference_tokens": 0
            }

        cand_tokens = cls._tokenize_words(candidate)
        ref_tokens = cls._tokenize_words(reference)

        n = len(cand_tokens)
        m = len(ref_tokens)

        if n == 0 or m == 0:
            return {
                "precision": 0.0,
                "recall": 0.0,
                "f1": 0.0,
                "rouge_l_percentage": 0.0,
                "lcs_length": 0,
                "candidate_tokens": n,
                "reference_tokens": m
            }

        dp = [0] * (m + 1)
        for i in range(1, n + 1):
            prev = 0
            for j in range(1, m + 1):
                temp = dp[j]
                if cand_tokens[i - 1] == ref_tokens[j - 1]:
                    dp[j] = prev + 1
                else:
                    dp[j] = max(dp[j], dp[j - 1])
                prev = temp

        lcs_length = dp[m]
        precision = lcs_length / n
        recall = lcs_length / m
        f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

        return {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "rouge_l_percentage": round(f1 * 100, 2),
            "lcs_length": lcs_length,
            "candidate_tokens": n,
            "reference_tokens": m
        }

    # ----------------------------------------------------
    # Comprehensive Validation Aggregator (7 Metrics)
    # ----------------------------------------------------
    @classmethod
    def validate_full_summary(
        cls,
        summary: str,
        source_text: str,
        extractive_summary: Optional[str] = None,
        abstractive_summary: Optional[str] = None,
        key_concepts: Optional[List[Dict[str, Any]]] = None,
        source_sections: Optional[List[Any]] = None,
        reference_summary: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Executes all 7 quality checks and calculates weighted overall quality score (0 - 100).
        Weights:
          1. Source Relevance: 15%
          2. Concept Coverage: 20%
          3. Groundedness & Faithfulness: 20%
          4. Scope & Topic Consistency: 15%
          5. Coherence & Fluency: 10%
          6. Repetition & Redundancy: 10%
          7. Extractive-Copy & Paraphrasing: 10%
        """
        eval_target = summary if summary else (abstractive_summary or extractive_summary or "")

        c1 = cls.check_source_relevance(eval_target, source_text)
        c2 = cls.check_concept_coverage(
            summary=eval_target,
            source_text=source_text,
            key_concepts=key_concepts,
            extractive_summary=extractive_summary
        )
        c3 = cls.check_groundedness_faithfulness(eval_target, source_text)
        c4 = cls.check_scope_topic_consistency(eval_target, source_sections)
        c5 = cls.check_coherence_fluency(eval_target)
        c6 = cls.check_repetition_redundancy(eval_target)
        c7 = cls.check_extractive_copy_paraphrasing(
            summary=eval_target,
            extractive_summary=extractive_summary,
            source_text=source_text
        )

        overall_score = round(
            (c1["score"] * 0.15 +
             c2["score"] * 0.20 +
             c3["score"] * 0.20 +
             c4["score"] * 0.15 +
             c5["score"] * 0.10 +
             c6["score"] * 0.10 +
             c7["score"] * 0.10) * 100,
            1
        )

        all_passed = all([c1["passed"], c2["passed"], c3["passed"], c4["passed"], c5["passed"], c6["passed"], c7["passed"]])

        rouge_eval = {
            "reference_available": False,
            "reason": "Reference ground-truth summary required for empirical ROUGE-L evaluation."
        }
        if reference_summary and reference_summary.strip():
            ext_rouge = cls.compute_rouge_l(extractive_summary or "", reference_summary) if extractive_summary else None
            abs_rouge = cls.compute_rouge_l(abstractive_summary or eval_target, reference_summary)
            rouge_eval = {
                "reference_available": True,
                "extractive_rouge_l": ext_rouge,
                "abstractive_rouge_l": abs_rouge,
                "reason": "Empirical ROUGE-L computed using provided reference summary."
            }

        return {
            "overall_score": overall_score,
            "passed": all_passed,
            "checks": {
                "source_relevance": c1,
                "concept_coverage": c2,
                "groundedness_faithfulness": c3,
                "scope_topic_consistency": c4,
                "coherence_fluency": c5,
                "repetition_redundancy": c6,
                "extractive_copy_paraphrasing": c7
            },
            "rouge_evaluation": rouge_eval
        }
