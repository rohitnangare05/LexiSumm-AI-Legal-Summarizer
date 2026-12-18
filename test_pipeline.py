
"""
Comprehensive Test Suite for Legal Text Summarizer Pipeline Improvements.
Tests:
1. Word Repair & De-hyphenation
2. Running Header & PDF Page Artifact Stripping
3. Legal Structure Detection (Chapter -> Section -> Explanation -> Illustration)
4. Section-Aware Extractive Summarization (Zero Section Mixing)
5. Abstractive vs Extractive Distinction (No Clone Summaries)
6. 6-Point Summary Validation Engine
7. End-to-End Extraction and Summarization on Real Workspace Files
"""

import sys
import os
import unittest

from legal_preprocessor import clean_legal_text, repair_broken_words, clean_page_lines
from legal_structure import LegalDocumentParser, LegalSection, chunk_by_legal_sections
from summary_validator import SummaryValidator
from summarizer import (
    clean_text,
    extract_text,
    extractive_summarize_text,
    abstractive_summarize_text,
    summarize_text,
    validate_summary_quality
)


class TestLegalPreprocessor(unittest.TestCase):

    def test_word_repair_known_splits(self):
        sample = "The con sequence of his act was that he de ceives the inno cent person with defilem ent and offenc es."
        repaired = repair_broken_words(sample)
        self.assertIn("consequence", repaired)
        self.assertIn("deceives", repaired)
        self.assertIn("innocent", repaired)
        self.assertIn("defilement", repaired)
        self.assertIn("offences", repaired)
        self.assertNotIn("con sequence", repaired)
        self.assertNotIn("de ceives", repaired)

    def test_hyphenated_line_breaks(self):
        sample = "The crimi-\nnal act caused immense pun-\nishment."
        repaired = repair_broken_words(sample)
        self.assertIn("criminal", repaired)
        self.assertIn("punishment", repaired)

    def test_page_header_and_footnote_removal(self):
        raw_lines = [
            "14 THE INDIAN PENAL CODE",
            "CHAPTER IV",
            "GENERAL EXCEPTIONS",
            "94. Act to which a person is compelled by threats.",
            "Except murder, and offences against the State punishable with death.",
            "1. The Indian Penal Code has been extended to Berar by Act 4 of 1941.",
            "72"
        ]
        cleaned = clean_page_lines(raw_lines)
        cleaned_text = "\n".join(cleaned)
        self.assertNotIn("14 THE INDIAN PENAL CODE", cleaned_text)
        self.assertNotIn("The Indian Penal Code has been extended", cleaned_text)
        self.assertIn("94. Act to which a person is compelled by threats.", cleaned_text)


class TestLegalStructureParser(unittest.TestCase):

    def setUp(self):
        self.sample_act_text = """
CHAPTER IV
GENERAL EXCEPTIONS

94. Act to which a person is compelled by threats.
Except murder, and offences against the State punishable with death, nothing is an offence which is done by a person who is compelled to do it by threats.
Explanation 1.—A person who, of his own accord joins a gang of dacoits is not entitled to the benefit.
Illustration: A, a smith, is forced by dacoits to take his tools and break open the door of a house.

CHAPTER XV
OF OFFENCES RELATING TO RELIGION

295. Injuring or defiling place of worship.
Whoever destroys, damages or defiles any place of worship with intent to insult the religion of any class of persons shall be punished with imprisonment.

CHAPTER XVII
OF OFFENCES AGAINST PROPERTY

415. Cheating.
Whoever, by deceiving any person, fraudulently or dishonestly induces the person so deceived to deliver any property.
Illustration: A, by falsely pretending to be in the Civil Service, intentionally deceives Z.
"""

    def test_parse_sections(self):
        sections = LegalDocumentParser.parse_document(self.sample_act_text)
        self.assertTrue(len(sections) >= 3)
        sec_ids = [s.section_id for s in sections]
        self.assertTrue(any("94" in sid for sid in sec_ids))
        self.assertTrue(any("295" in sid for sid in sec_ids))
        self.assertTrue(any("415" in sid for sid in sec_ids))

    def test_section_hierarchy_preserved(self):
        sections = LegalDocumentParser.parse_document(self.sample_act_text)
        sec_94 = next(s for s in sections if "94" in s.section_id)
        self.assertTrue(len(sec_94.explanations) > 0)
        self.assertTrue(len(sec_94.illustrations) > 0)
        self.assertIn("dacoits", sec_94.explanations[0])


class TestSectionAwareSummarization(unittest.TestCase):

    def setUp(self):
        self.multi_section_text = """
SECTION 94: Act to which a person is compelled by threats.
Except murder, and offences against the State punishable with death, nothing is an offence which is done by a person who is compelled to do it by threats, which, at the time of doing it, reasonably cause the apprehension that instant death to that person will otherwise be the consequence. Explanation 1.—A person who, of his own accord, or by reason of a threat of being beaten, joins a gang of dacoits, knowing their character, is not entitled to the benefit of this exception.

SECTION 295: Injuring or defiling place of worship.
Whoever destroys, damages or defiles any place of worship, or any object held sacred by any class of persons with the intention of thereby insulting the religion of any class of persons, shall be punished with imprisonment of either description for a term which may extend to two years, or with fine, or with both.

SECTION 415: Cheating.
Whoever, by deceiving any person, fraudulently or dishonestly induces the person so deceived to deliver any property to any person, or to consent that any person shall retain any property, or intentionally induces the person so deceived to do or omit to do anything which he would not do or omit if he were not so deceived, is said to cheat.
"""

    def test_extractive_no_random_mixing(self):
        summary = extractive_summarize_text(self.multi_section_text, length='medium', algorithm='lsa')
        self.assertTrue(len(summary) > 0)
        # Ensure that Section headers are preserved and not mashed into a single sentence soup
        self.assertIn("Section 94", summary)
        self.assertIn("Section 295", summary)


class TestValidationSuite(unittest.TestCase):

    def test_validation_clean_summary(self):
        source = "Freedom of speech and expression is a fundamental constitutional right guaranteed under Article 19. It protects political discourse, artistic expression, and press freedom subject to reasonable restrictions."
        summary = "Article 19 guarantees freedom of speech and expression as a fundamental right protecting public discourse and media freedom."
        
        report = validate_summary_quality(summary, source)
        self.assertTrue(report["passed"])
        self.assertGreaterEqual(report["overall_score"], 80.0)

    def test_validation_detects_identical_clone(self):
        text = "This is an extractive sentence picked verbatim."
        c5 = SummaryValidator.check_extractive_vs_abstractive_similarity(text, text)
        self.assertFalse(c5["passed"])
        self.assertTrue(c5["is_identical"])

    def test_validation_detects_page_number_artifact(self):
        artifact = "72 73 74 75 Page 12 of 100 ARRANGEMENT OF SECTIONS"
        c6 = SummaryValidator.check_invalid_or_artifact_output(artifact)
        self.assertFalse(c6["passed"])


class TestRealWorkspaceFiles(unittest.TestCase):

    def test_freedom_of_speech_docx(self):
        path = "The Legal Rule of Freedom of Speech.docx"
        if os.path.exists(path):
            text = extract_text(path)
            self.assertTrue(len(text) > 100)
            ext_summary = extractive_summarize_text(text, length='medium', algorithm='lsa')
            self.assertTrue(len(ext_summary) > 50)
            val = validate_summary_quality(ext_summary, text)
            self.assertGreaterEqual(val["overall_score"], 70.0)

    def test_partnership_deed_pdf(self):
        path = "Partnership deed_5+.pdf"
        if os.path.exists(path):
            text = extract_text(path)
            self.assertTrue(len(text) > 50)
            ext_summary = extractive_summarize_text(text, length='short', algorithm='lexrank')
            self.assertTrue(len(ext_summary) > 20)


if __name__ == "__main__":
    unittest.main()
