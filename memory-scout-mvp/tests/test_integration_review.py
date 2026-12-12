"""Integration regressions for evidence UI privacy and honest coverage labels."""
from pathlib import Path
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from evidence_labels import coverage_summary
from fixtures import complete_claude_zip
from importers import import_files
from memory_pipeline import consolidate, technical_claim_supported
from test_workspace import draft_for
from workspace import Workspace
from workspace_test_support import isolated_workspace

APP = Path(__file__).resolve().parents[1] / "app.py"


class IntegrationReviewTests(unittest.TestCase):
    def test_assistant_advice_cannot_be_rewritten_as_the_users_suggestion(self):
        fact = {"quote": "Try adding offline reports.", "kind": "ai_suggestion",
                "origin": "assistant_suggestion", "timestamps": []}
        for text in ("The user suggested adding offline reports.", "用户建议增加离线报告。"):
            with self.subTest(text=text):
                self.assertFalse(technical_claim_supported({"text": text}, [fact]))
        self.assertTrue(technical_claim_supported(
            {"text": "The AI assistant suggested adding offline reports."}, [fact]))
        self.assertTrue(technical_claim_supported(
            {"text": "The user suggested adding offline reports."},
            [{**fact, "quote": "I suggested adding offline reports.", "kind": "context", "origin": "user_report"}]))

    def test_duplicate_reports_merge_across_updates_but_not_different_projects(self):
        def fact(theme, sid, date):
            return {"quote": "I finished CSV import.", "kind": "progress",
                    "origin": "user_report", "theme": theme,
                    "source_ids": [sid], "record_keys": [sid], "timestamps": [date]}

        facts = [fact("Comet study and local expense tracker", "early", "2026-01-01"),
                 fact("Comet expense tracker update", "later", "2026-02-01"),
                 fact("Comet inventory tracker", "other", "2026-02-02")]
        consolidated = consolidate(facts)
        self.assertEqual(len(consolidated), 2)
        merged = next(f for f in consolidated if "early" in f["source_ids"])
        self.assertEqual(merged["source_ids"], ["early", "later"])
        self.assertEqual(merged["timestamps"], ["2026-01-01", "2026-02-01"])
        self.assertEqual(next(f for f in consolidated if "other" in f["source_ids"])["source_ids"], ["other"])

    def test_claim_mapping_does_not_render_untrusted_remote_images(self):
        with isolated_workspace() as directory, patch(
                "extraction_view.local_models", return_value=["fictional-model"]):
            workspace = Workspace(directory)
            raw = complete_claude_zip()
            imported = workspace.import_dataset(import_files([("fictional.zip", raw)]))
            draft = draft_for(workspace.dataset([imported]))
            draft["sections"] = [{
                "heading": "Python ![fictional-image-heading](https://example.invalid/heading)",
                "paragraphs": [{"sentences": [{
                    "text": "Fictional progress ![fictional-image-claim](https://example.invalid/claim) <img src=x>",
                    "fact_ids": ["F1"], "origin": "user_report"}]}]}]
            operation = workspace.start_extraction("Fictional request", {"source_ids": [imported]})
            workspace.finish_extraction(operation, draft)
            app = AppTest.from_file(str(APP)).run()
            next(b for b in app.button if b.label == "Extraction History").click().run()
            next(b for b in app.button if b.label == "Reopen draft").click().run()
            self.assertFalse(app.exception)
            mapping = next(item.value for item in app.markdown if "fictional-image-claim" in item.value)
            self.assertIn("fictional-image-heading", mapping)
            self.assertNotIn("![", mapping)
            self.assertNotIn("<img", mapping)
            self.assertTrue(any("supported by F1" in item.value for item in app.caption))

    def test_budget_omissions_are_candidates_not_verified_relevance(self):
        message, partial = coverage_summary({
            "searched_excerpts": 500, "corpus_excerpts": 500,
            "selected_excerpts": 3, "matching_context_excerpts": 10,
            "omitted_by_context_budget": 7})
        self.assertTrue(partial)
        self.assertIn("7 matching/context candidates", message)
        self.assertNotIn("7 relevant excerpts", message)
