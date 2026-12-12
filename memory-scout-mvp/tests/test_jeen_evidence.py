"""Evidence labels and Inspector behavior, using fictional data only."""
from pathlib import Path
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from evidence_labels import (claims_for_facts, coverage_summary, date_caveat, origin_label,
                             source_status, speaker_label)
from fixtures import complete_claude_zip
from workspace import Workspace
from workspace_test_support import isolated_workspace
from test_workspace import draft_for

APP = Path(__file__).resolve().parents[1] / "app.py"


def button(app, label):
    return next(b for b in app.button if b.label == label)


class InspectorTests(unittest.TestCase):
    def setUp(self):
        context = isolated_workspace()
        self.root = context.__enter__()
        self.addCleanup(context.__exit__, None, None, None)
        patcher = patch("extraction_view.local_models", return_value=["unit-test-model"])
        patcher.start()
        self.addCleanup(patcher.stop)
        self.workspace = Workspace(self.root)

    def reopened_app(self, omitted=0):
        app = AppTest.from_file(str(APP)).run()
        app.file_uploader[0].set_value(("fictional.zip", complete_claude_zip(), "application/zip")).run()
        button(app, "Import files").click().run()
        dataset = app.session_state["dataset"]
        source_id = app.session_state["dataset_source_ids"][0]
        draft = draft_for(dataset)
        draft["retrieval"]["omitted_by_context_budget"] = omitted
        history = self.workspace.start_extraction("Fictional query", {"source_ids": [source_id]})
        self.workspace.finish_extraction(history, draft)
        app = AppTest.from_file(str(APP)).run()
        button(app, "Extraction History").click().run()
        button(app, "Reopen draft").click().run()
        return app

    def captions(self, app):
        return [c.value for c in app.caption]

    def test_inspector_explains_origin_coverage_and_date(self):
        app = self.reopened_app(omitted=3)
        self.assertFalse(app.exception)
        text = "\n".join(self.captions(app) + [w.value for w in app.warning])
        self.assertIn("You reported this", text)
        self.assertIn("read only", text)
        self.assertIn("does not mean every matching record", text)
        self.assertIn("not an inferred", text)

    def test_deleted_source_is_flagged_and_library_notes_unreverified_edits(self):
        app = self.reopened_app()
        app.text_input(key="draft_title").set_value("Saved learning")
        button(app, "Save to Memory Library").click().run()
        button(app, "Sources").click().run()
        next(c for c in app.checkbox if c.label == "Remove this source and its original upload files").check().run()
        button(app, "Delete source").click().run()
        button(app, "▤ Saved learning").click().run()
        self.assertFalse(app.exception)
        warnings = " ".join(w.value for w in app.warning)
        self.assertIn("All original sources for this fact are unavailable", warnings)
        self.assertIn("Original source unavailable", warnings)
        self.assertTrue(any("not automatically reverified" in c for c in self.captions(app)))


class LabelTests(unittest.TestCase):
    def test_origins_are_distinguished(self):
        self.assertIn("You reported", origin_label("user_report"))
        self.assertIn("not completed", origin_label("assistant_suggestion"))
        self.assertIn("unverified", origin_label("imported_memory"))
        self.assertIn("Unknown", origin_label("surprise"))
        self.assertIn("Unknown", origin_label(None))

    def test_speaker_and_date_caveat(self):
        memory = {"source_type": "saved_memory", "role": "saved_memory"}
        chat = {"source_type": "conversation", "role": "assistant"}
        self.assertIn("AI-generated", speaker_label(memory))
        self.assertIn("AI assistant", speaker_label(chat))
        self.assertIn("not the date", date_caveat(memory))
        self.assertIn("not an inferred", date_caveat(chat))

    def test_coverage_never_claims_everything_was_read(self):
        text, partial = coverage_summary({"searched_excerpts": 500, "corpus_excerpts": 500,
                                          "selected_excerpts": 40, "omitted_by_context_budget": 12})
        self.assertTrue(partial)
        self.assertIn("read only 40", text)
        self.assertIn("does not mean every matching record", text)
        self.assertIn("12", text)
        _, partial = coverage_summary({"searched_excerpts": 5, "corpus_excerpts": 5,
                                       "selected_excerpts": 5, "omitted_by_context_budget": 0})
        self.assertFalse(partial)

    def test_source_status(self):
        sources = {"a": {"available": True}, "b": {"available": False}}
        self.assertEqual(source_status({"source_ids": ["a"]}, sources), "ok")
        self.assertEqual(source_status({"source_ids": ["a", "b"]}, sources), "partial")
        self.assertEqual(source_status({"source_ids": ["b", "missing"]}, sources), "unavailable")
        self.assertEqual(source_status({"source_ids": []}, sources), "unavailable")

    def test_claims_flatten(self):
        sections = [{"heading": "Python", "paragraphs": [{"sentences": [
            {"text": "I finished a loop exercise.", "fact_ids": ["F1"], "origin": "user_report"}]}]}, {"paragraphs": []}]
        self.assertEqual(claims_for_facts(sections), [("Python", "I finished a loop exercise.", ["F1"], "user_report")])
        self.assertEqual(claims_for_facts(None), [])


if __name__ == "__main__":
    unittest.main()
