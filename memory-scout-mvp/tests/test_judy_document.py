"""Fictional fixtures for Judy's document heading regressions."""
from copy import deepcopy
import unittest
from unittest.mock import patch

from memory_pipeline import consolidate, group_document, render_document, synthesize


class DocumentHeadingTests(unittest.TestCase):
    def document(self, translated):
        facts = [{"id": "F1", "quote": "I finished the Python parser.",
                  "kind": "progress", "origin": "user_report", "theme": "Python project",
                  "timestamps": ["2026-01-01"], "source_ids": ["fictional-1"]}]
        sections = [{"heading": "History", "paragraphs": [{"sentences": [
            {"text": "The user finished the Python parser.", "fact_ids": ["F1"],
             "origin": "user_report"}]}]}]
        responses = [
            {"themes": [{"heading": "Python project", "fact_ids": ["F1"]}]},
            {"titles": [{"original": "Python project", "chinese": translated}]},
        ]
        with patch('memory_pipeline.chat_json', side_effect=responses):
            return group_document(sections, facts, 'Chinese', 'fictional-model', lambda _: None)

    def test_unusable_translation_keeps_original_heading(self):
        for translated in ('', '   ', '\n\t'):
            with self.subTest(translated=translated):
                sections = self.document(translated)
                self.assertEqual(sections[0]['heading'], 'Python project')
                self.assertIn('## Python project', render_document(sections))
                self.assertEqual(sections[0]['paragraphs'][0]['sentences'][0]['fact_ids'], ['F1'])

    def test_valid_translation_is_trimmed(self):
        self.assertEqual(self.document('  Python 项目  ')[0]['heading'], 'Python 项目')


class FactPreservationTests(unittest.TestCase):
    def fact(self, quote, theme="Expense tracker", origin="user_report", kind="progress", date="2026-01-01", source="s1"):
        return {"id": "original-" + source, "quote": quote, "theme": theme,
                "origin": origin, "kind": kind, "timestamps": [date],
                "source_ids": [source], "record_keys": ["record-" + source]}

    def test_identical_words_in_different_projects_keep_their_context(self):
        facts = [self.fact("I finished CSV import.", theme="Expense tracker"),
                 self.fact("I finished CSV import.", theme="Inventory tool", source="s2")]
        result = consolidate(facts)
        self.assertEqual(len(result), 2)
        self.assertEqual({f["theme"] for f in result}, {"Expense tracker", "Inventory tool"})
        self.assertEqual({s for f in result for s in f["source_ids"]}, {"s1", "s2"})

    def test_duplicates_merge_provenance_without_erasing_updates_or_origins(self):
        facts = [self.fact("I imported 12 rows using transaction_id."),
                 self.fact("I imported 12 rows using transaction_id.", source="s2", date="2026-01-02"),
                 self.fact("I have not fixed rounding in Python 3.11.", kind="problem", source="s3"),
                 self.fact("I fixed rounding in Python 3.11.", source="s4", date="2026-02-01"),
                 self.fact("I imported 12 rows using transaction_id.", origin="imported_memory", source="s5")]
        before = deepcopy(facts)
        result = consolidate(facts)
        self.assertEqual(len(result), 4)
        merged = next(f for f in result if f['source_ids'] == ['s1', 's2'])
        self.assertEqual(merged['record_keys'], ['record-s1', 'record-s2'])
        self.assertEqual(merged['timestamps'], ['2026-01-01', '2026-01-02'])
        self.assertEqual({f['quote'] for f in result}, {f['quote'] for f in facts})
        self.assertEqual(facts, before)

    def test_rejected_and_omitted_prose_keeps_every_fact_as_attributed_fallback(self):
        facts = consolidate([
            self.fact("I have not fixed rounding in Python 3.11; transaction_id keeps 12 rows.", kind="problem"),
            self.fact("Try pytest before deploying.", origin="assistant_suggestion", kind="ai_suggestion", source="s2"),
            self.fact("The user completed the inventory tool.", origin="imported_memory", kind="imported_memory", source="s3"),
            self.fact("I plan to test 20 CSV files.", kind="goal", source="s4", date="2026-02-01")])
        before = deepcopy(facts)
        def reply(*args, **kwargs):
            stage = kwargs['stage']
            if stage == 'narrative_generation':
                return {'clauses': [{'fact_id': facts[0]['id'], 'text': 'The user mastered Python 9.99.'}]}
            if stage == 'final_validation':
                return {'checks': []}
            if stage == 'consolidation':
                return {'themes': [{'heading': 'Local projects', 'fact_ids': [f['id'] for f in facts]}]}
            self.fail('Unexpected stage: ' + stage)
        with patch('memory_pipeline.chat_json', side_effect=reply):
            sections, notes = synthesize(facts, 'Summarize fictional progress', 'English', 'fictional-model', lambda _: None)
        claims = [c for s in sections for p in s['paragraphs'] for c in p['sentences']]
        self.assertEqual({fid for c in claims for fid in c['fact_ids']}, {f['id'] for f in facts})
        self.assertTrue(all(c['source_based_rewrite'] for c in claims))
        self.assertTrue(notes)
        document = render_document(sections)
        prose = ' '.join(c['text'] for c in claims)
        for value in ('not fixed', '3.11', 'transaction_id', '12', '20', 'plan'):
            self.assertIn(value, prose)
        self.assertIn('AI suggestion (not confirmed as completed)', document)
        self.assertIn('Imported AI memory (unverified)', document)
        self.assertNotIn('9.99', document)
        self.assertEqual(facts, before)


if __name__ == '__main__':
    unittest.main()
