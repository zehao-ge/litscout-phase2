"""Fictional model-boundary regressions; live inference is tested separately."""
from dataclasses import replace
import json
import unittest
from unittest.mock import patch

from core import Source
from extraction import ModelError
from memory_pipeline import KINDS, extract_facts, parse_facts


def source(sid, text="I completed Python exercises.", role="user", **extra):
    return Source(sid, "fictional-python", "Fictional Python practice", None, sid,
                  role, "2026-01-01T10:00:00Z", text, text, **extra)


def response(verdicts):
    return {"facts": {sid: {"reason": "Fictional subject match explanation.",
                            "subject_match": verdict}
                      for sid, verdict in verdicts.items()}}


class FactExtractionTests(unittest.TestCase):
    def setUp(self):
        self.sources = [
            source("user", "I plan to learn Python JSON parsing."),
            source("assistant", "Try Python decorators next.", "assistant"),
            source("memory", "The user may want Python recursion practice.",
                   "saved_memory", source_type="saved_memory"),
        ]
        self.request = "Reconstruct my Python learning, suggestions and next goals."
        self.policy = {"restricted": False, "allowed_kinds": list(KINDS)}
        self.policy_outputs = []
        self.translation_outputs = []
        self.translation_calls = []
        self.topic_outputs = []
        self.topic_calls = []
        self.policy_calls = []
        self.patcher = patch("memory_pipeline.chat_json", side_effect=self.generate)
        self.chat = self.patcher.start()
        self.addCleanup(self.patcher.stop)

    @staticmethod
    def next_output(queue):
        item = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(item, Exception):
            raise item
        return item

    def generate(self, system, payload, schema, model, **kwargs):
        call = (system, payload, schema, kwargs)
        if kwargs["stage"] == "fact_request_scope":
            self.policy_calls.append(call)
            return self.next_output(self.policy_outputs) if self.policy_outputs else self.policy
        if kwargs["stage"] == "fact_request_translation":
            self.translation_calls.append(call)
            if self.translation_outputs:
                return self.next_output(self.translation_outputs)
            key = next(iter(schema["properties"]))
            return {key: ["piano sight reading"] if key == "english_topics" else ["钢琴", "视奏", "练习"]}
        self.topic_calls.append(call)
        if self.topic_outputs:
            return self.next_output(self.topic_outputs)
        return response({s["source_id"]: True for s in payload["sources"]})

    def extract(self, sources=None):
        return extract_facts(self.sources if sources is None else sources,
                             self.request, "fictional-model", lambda _: None)

    def test_all_origins_retain_original_quotes_ids_and_dates(self):
        facts, notes = self.extract()
        self.assertEqual({f["origin"] for f in facts},
                         {"user_report", "assistant_suggestion", "imported_memory"})
        original = {s.source_id: s for s in self.sources}
        for fact in facts:
            self.assertEqual(fact["quote"], original[fact["source_ids"][0]].excerpt)
            self.assertEqual(fact["timestamps"], ["2026-01-01T10:00:00Z"])
        self.assertEqual(next(f for f in facts if f["origin"] == "user_report")["kind"], "goal")
        self.assertEqual(notes, [])
        self.assertEqual(len(self.topic_calls), 1)

    def test_model_schema_requires_each_source_key_instead_of_array_length(self):
        self.extract()
        schema = self.topic_calls[0][2]["properties"]["facts"]
        self.assertEqual(schema["type"], "object")
        self.assertEqual(set(schema["required"]), {"E1", "E2", "E3"})
        self.assertFalse(schema["additionalProperties"])

    def test_topic_matching_uses_bounded_context_without_authorship_metadata(self):
        excerpt = "This is only a suggestion."
        text = "Python practice. " + excerpt + " More fictional context. " * 100
        original = source("assistant", excerpt, "assistant")
        original = replace(original, message_text=text)
        facts, _ = self.extract([original])
        item = self.topic_calls[0][1]["sources"][0]
        self.assertNotIn("role", item)
        self.assertNotIn("origin", item)
        self.assertNotIn("source_type", item)
        self.assertIn(excerpt, item["message_context"])
        self.assertLessEqual(len(item["message_context"]), 1000)
        self.assertEqual(facts[0]["origin"], "assistant_suggestion")
        self.assertEqual(facts[0]["quote"], excerpt)

    def test_request_restrictions_are_assessed_without_source_evidence(self):
        self.extract()
        self.assertEqual(set(self.policy_calls[0][1]), {"request", "kinds"})

    def test_duplicate_id_cannot_hide_a_missing_assessment(self):
        self.topic_outputs = [{"facts": [
            {"source_id": sid, "reason": "Fictional explanation.", "subject_match": True}
            for sid in ("E1", "E1", "E3")]}]
        with self.assertRaisesRegex(ModelError, "failed after 3 attempts: missing=1, duplicates=1"):
            self.extract()
        self.assertEqual(len(self.topic_calls), 3)

    def test_missing_assessment_retries_and_recovers(self):
        self.topic_outputs = [response({"E1": True, "E3": True}),
                              response({"E1": True, "E2": True, "E3": True})]
        facts, notes = self.extract()
        self.assertEqual(len(facts), 3)
        self.assertIn("missing=1", notes[0])
        self.assertEqual(self.topic_calls[-1][1]["previous_response_errors"]["missing"], 1)

    def test_invalid_topic_outputs_fail_after_three_attempts(self):
        invalid = [
            {}, {"facts": None}, {"facts": []}, {"facts": {}},
            response({"E1": "false"}), response({"unknown": True}),
            {"facts": {"E1": {"subject_match": True}}},
            {"facts": {"E1": {"subject_match": True, "reason": " "}}},
            {"facts": {"E1": {"subject_match": True, "reason": "x" * 241}}},
            {"facts": {"E1": {"subject_match": True, "reason": "A reason.", "quote": "invented"}}},
            {"facts": {"E1": {"subject_match": True, "reason": "A reason.", "source_id": "E1"}}},
        ]
        for answer in invalid:
            with self.subTest(answer=answer):
                self.topic_calls.clear()
                self.topic_outputs = [answer]
                with self.assertRaises(ModelError):
                    self.extract([self.sources[0]])
                self.assertEqual(len(self.topic_calls), 3)

    def test_exclusion_review_can_recover_related_advice_and_memory(self):
        self.topic_outputs = [response({"E1": True, "E2": False, "E3": False}),
                              response({"E2": True, "E3": True})]
        facts, notes = self.extract()
        self.assertEqual({f["origin"] for f in facts},
                         {"user_report", "assistant_suggestion", "imported_memory"})
        self.assertEqual(self.topic_calls[-1][3]["stage"], "fact_relevance_review")
        self.assertEqual({s["source_id"] for s in self.topic_calls[-1][1]["sources"]}, {"E2", "E3"})
        self.assertIn("retained 2 previously excluded sources", notes[0])

    def test_unrelated_sources_of_every_origin_remain_excluded(self):
        self.topic_outputs = [response({"E1": False, "E2": False, "E3": False})]
        self.assertEqual(self.extract(), ([], []))
        self.assertEqual(len(self.topic_calls), 2)

    def test_positive_decisions_without_topic_cues_get_independent_contrast_checks(self):
        self.request = "Summarize my clinical hypertension trial results."
        self.topic_outputs = [response({"E1": True, "E2": True, "E3": True}),
                              response({"E1": False}), response({"E2": False}), response({"E3": False})]
        facts, notes = self.extract()
        self.assertEqual(facts, [])
        self.assertEqual([call[3]["stage"] for call in self.topic_calls[1:]], ["fact_topic_check"] * 3)
        self.assertIn("excluded 3 unrelated sources", notes[0])

    def test_no_literal_word_overlap_does_not_automatically_exclude_translations(self):
        self.request = "My piano sight-reading practice"
        original = source("zh", "我已经完成钢琴视奏练习。")
        original = replace(original, conversation_title="日常练习")
        facts, _ = self.extract([original])
        self.assertEqual(facts[0]["quote"], original.excerpt)
        self.assertEqual(len(self.translation_calls), 1)
        self.assertEqual(self.topic_calls[0][1]["topic_translation_aid"], "钢琴 视奏 练习")

    def test_incomplete_topic_translation_is_not_silently_accepted(self):
        self.translation_outputs = [{"chinese_topics": [" "]}]
        original = source("zh", "我已经完成钢琴视奏练习。")
        with self.assertRaisesRegex(ModelError, "translation was incomplete after 3 attempts"):
            self.extract([original])
        self.assertEqual(len(self.translation_calls), 3)
        self.assertEqual(self.topic_calls, [])

    def test_chinese_request_uses_english_matching_aid_but_keeps_original_scope_and_evidence(self):
        self.request = "整理我的钢琴视奏练习"
        self.translation_outputs = [{"english_topics": ["piano sight reading"]}]
        original = source("en", "I completed piano sight-reading drills.")
        facts, _ = self.extract([original])
        self.assertEqual(self.policy_calls[0][1]["request"], self.request)
        self.assertEqual(self.topic_calls[0][1]["request"], "piano sight reading")
        self.assertEqual(facts[0]["quote"], original.excerpt)
        self.assertEqual(facts[0]["source_ids"], [original.source_id])

    def test_translation_in_wrong_language_is_retried_before_matching(self):
        self.request = "整理我的钢琴视奏练习"
        self.translation_outputs = [{"english_topics": ["钢琴视奏练习"]},
                                    {"english_topics": ["piano sight reading"]}]
        facts, notes = self.extract([source("en", "I completed piano sight-reading drills.")])
        self.assertEqual(len(self.translation_calls), 2)
        self.assertEqual(len(facts), 1)
        self.assertTrue(any("target language" in n for n in notes))

    def test_chinese_topic_translation_can_retain_english_technical_names(self):
        self.translation_outputs = [{"chinese_topics": ["Python", "编程学习"]}]
        original = source("zh", "我已经完成 Python 练习。")
        facts, _ = self.extract([original])
        self.assertEqual(len(self.translation_calls), 1)
        self.assertEqual(facts[0]["quote"], original.excerpt)
        self.assertEqual(self.topic_calls[0][1]["topic_translation_aid"], "Python 编程学习")

    def test_shared_title_does_not_bypass_a_topic_contrast_check(self):
        self.request = "Reconstruct my piano practice history."
        original = replace(source("garden", "Try planting rosemary in your garden.", "assistant"),
                           conversation_title="Piano practice")
        self.topic_outputs = [response({"E1": True}), response({"E1": False})]
        facts, _ = self.extract([original])
        self.assertEqual(facts, [])
        self.assertEqual(self.topic_calls[-1][3]["stage"], "fact_topic_check")

    def test_completed_work_only_filters_plans_questions_advice_memory_and_negation(self):
        self.request = "Only list completed user work."
        self.policy = {"restricted": True, "allowed_kinds": ["progress"]}
        sources = [
            source("done", "I completed Python exercises."),
            source("plan", "I plan to practice Python."),
            source("question", "Have I completed Python exercises?"),
            source("ai", "Try more Python exercises.", "assistant"),
            source("saved", "The user completed Python exercises.", "saved_memory", source_type="saved_memory"),
            source("denied", "I have not used Docker."),
        ]
        facts, notes = self.extract(sources)
        self.assertEqual([f["source_ids"] for f in facts], [["done"]])
        self.assertTrue(any("explicit request restrictions excluded 5 facts" in n for n in notes))

    def test_unsupported_origin_types_can_be_explicitly_excluded(self):
        self.policy = {"restricted": True, "allowed_kinds": ["progress", "goal", "question", "context"]}
        facts, _ = self.extract()
        self.assertEqual([f["origin"] for f in facts], ["user_report"])

    def test_unrestricted_policy_does_not_silently_drop_missing_kinds(self):
        self.policy = {"restricted": False, "allowed_kinds": ["progress"]}
        facts, _ = self.extract()
        self.assertEqual(len(facts), 3)

    def test_invalid_scope_outputs_fail_before_evidence_is_assessed(self):
        for policy in ({}, {"restricted": "false", "allowed_kinds": []},
                       {"restricted": True, "allowed_kinds": ["invented"]},
                       {"restricted": True, "allowed_kinds": ["progress", "progress"]}):
            with self.subTest(policy=policy):
                self.policy_calls.clear()
                self.policy_outputs = [policy]
                with self.assertRaisesRegex(ModelError, "after 3 attempts"):
                    self.extract()
                self.assertEqual(len(self.policy_calls), 3)
                self.assertEqual(self.topic_calls, [])

    def test_scope_can_recover_from_an_incomplete_reply(self):
        self.policy_outputs = [{}, self.policy]
        facts, notes = self.extract()
        self.assertEqual(len(facts), 3)
        self.assertEqual(len(self.policy_calls), 2)
        self.assertIn("type restriction retry", notes[0])

    def test_incomplete_review_never_returns_partial_success(self):
        self.topic_outputs = [response({"E1": True, "E2": False, "E3": False}),
                              response({"E2": True})]
        with self.assertRaisesRegex(ModelError, "review failed after 3 attempts"):
            self.extract()
        self.assertEqual(len(self.topic_calls), 4)

    def test_batched_evidence_keeps_all_original_references(self):
        sources = [source(str(i)) for i in range(13)]
        facts, _ = self.extract(sources)
        self.assertEqual({sid for f in facts for sid in f["source_ids"]}, {str(i) for i in range(13)})
        self.assertEqual([len(c[1]["sources"]) for c in self.topic_calls], [6, 6, 1])

    def test_empty_input_avoids_all_model_calls(self):
        self.assertEqual(self.extract([]), ([], []))
        self.chat.assert_not_called()

    def test_duplicate_input_ids_fail_before_any_model_call(self):
        with self.assertRaisesRegex(ModelError, "duplicate input source IDs"):
            self.extract([source(str(i)) for i in range(6)] + [source("0")])
        self.chat.assert_not_called()

    def test_transport_failure_is_not_converted_into_irrelevance(self):
        self.topic_outputs = [ModelError("Transport unavailable")]
        with self.assertRaisesRegex(ModelError, "Transport unavailable"):
            self.extract()
        self.assertEqual(len(self.topic_calls), 1)

    def test_retry_diagnostics_do_not_echo_private_evidence_or_reasons(self):
        private = source("DO_NOT_ECHO_IDENTIFIER", "DO_NOT_ECHO_TEXT")
        self.topic_outputs = [response({"invented": True})]
        with self.assertRaises(ModelError) as error:
            self.extract([private])
        diagnostics = str(error.exception) + json.dumps(self.topic_calls[-1][1]["previous_response_errors"])
        self.assertNotIn(private.source_id, diagnostics)
        self.assertNotIn(private.excerpt, diagnostics)

    def test_random_namespaces_do_not_change_prompts_or_original_citations(self):
        first = [replace(s, source_id="namespace-one:" + s.source_id) for s in self.sources]
        second = [replace(s, source_id="namespace-two:" + s.source_id) for s in self.sources]
        first_facts, _ = self.extract(first)
        first_call = self.topic_calls[-1]
        second_facts, _ = self.extract(second)
        self.assertEqual(self.topic_calls[-1], first_call)
        self.assertEqual({sid for f in first_facts for sid in f["source_ids"]}, {s.source_id for s in first})
        self.assertEqual({sid for f in second_facts for sid in f["source_ids"]}, {s.source_id for s in second})

    def test_existing_literal_quote_and_authorship_guards_are_preserved(self):
        facts, rejected = parse_facts({"facts": [
            {"source_id": "assistant", "relevant": True, "quote": "The user mastered Python."},
            {"source_id": "memory", "relevant": True, "kind": "progress"},
            {"source_id": "unknown", "relevant": True},
        ]}, self.sources)
        self.assertEqual(rejected, 2)
        self.assertEqual(len(facts), 1)
        self.assertEqual(facts[0]["origin"], "imported_memory")
        self.assertEqual(facts[0]["kind"], "imported_memory")

    def test_questions_and_technical_details_preserve_original_meaning(self):
        sources = [source("q", "Have I completed the Python 3.11 exercises?"),
                   source("p", "I plan to use SQLite with UNIQUE transaction_id."),
                   source("n", "I have not used Docker.")]
        facts, _ = self.extract(sources)
        by_id = {f["source_ids"][0]: f for f in facts}
        self.assertEqual(by_id["q"]["kind"], "question")
        self.assertEqual(by_id["p"]["kind"], "goal")
        self.assertIn("UNIQUE transaction_id", by_id["p"]["quote"])
        self.assertEqual(by_id["n"]["quote"], sources[2].excerpt)


if __name__ == "__main__":
    unittest.main()
