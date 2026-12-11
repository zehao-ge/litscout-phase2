import unittest
from dataclasses import replace

from core import Source
from retrieval import retrieve


def source(
    sid,
    text,
    role="user",
    conversation="conv",
    title="Conversation",
    timestamp="2026-01-01T00:00:00+00:00",
):
    return Source(
        sid,
        conversation,
        title,
        None,
        sid,
        role,
        timestamp,
        text,
        text,
        source_filename="fictional.json",
    )


class LanyiRetrievalTests(unittest.TestCase):

    def test_early_middle_late_records_are_all_retrieved(self):
        sources = [
            source(
                "early",
                "I started learning Python.",
                conversation="python",
                timestamp="2026-01-01T00:00:00+00:00",
            ),
            source(
                "middle",
                "I finished SQLite integration.",
                conversation="python",
                timestamp="2026-02-01T00:00:00+00:00",
            ),
            source(
                "late",
                "I now write pytest tests for the tracker.",
                conversation="python",
                timestamp="2026-03-01T00:00:00+00:00",
            ),
        ]

        result = retrieve(
            sources,
            {
                "queries": [
                    "Python SQLite pytest"
                ],
                "broad": False,
            },
            24000,
        )

        ids = {s.source_id for s in result.sources}

        self.assertIn("early", ids)
        self.assertIn("middle", ids)
        self.assertIn("late", ids)

    def test_latest_update_is_not_lost(self):
        sources = [
            source(
                "old",
                "I use Docker.",
                conversation="project",
                timestamp="2026-01-01T00:00:00+00:00",
            ),
            source(
                "new",
                "I decided not to use Docker and will keep everything local.",
                conversation="project",
                timestamp="2026-03-01T00:00:00+00:00",
            ),
        ]

        result = retrieve(
            sources,
            {
                "queries": ["Docker local"],
                "broad": False,
            },
            24000,
        )

        texts = " ".join(s.excerpt for s in result.sources)

        self.assertIn("not to use Docker", texts)

    def test_unrelated_conversations_do_not_dominate(self):
        noise = [
            source(
                f"noise{i}",
                "I cooked pasta today.",
                conversation=f"food{i}",
            )
            for i in range(80)
        ]

        robotics = [
            source(
                "robot1",
                "I learned robot arm calibration.",
                conversation="robotics",
            ),
            source(
                "robot2",
                "ROS2 communication now works.",
                conversation="robotics",
            ),
        ]

        result = retrieve(
            noise + robotics,
            {
                "queries": ["robot ROS2 arm"],
                "broad": False,
            },
            24000,
        )

        texts = " ".join(s.excerpt for s in result.sources)

        self.assertIn("robot arm", texts)
        self.assertIn("ROS2", texts)

    def test_chinese_and_english_match_same_topic(self):
        chinese = source(
            "zh",
            "我完成了机械臂控制。",
            conversation="robotics",
        )

        english = source(
            "en",
            "I completed robot arm control.",
            conversation="robotics",
        )

        result = retrieve(
            [chinese, english],
            {
                "queries": [
                    "robot arm",
                    "机械臂",
                ],
                "broad": False,
            },
        )

        ids = {s.source_id for s in result.sources}

        self.assertEqual(ids, {"zh", "en"})

    def test_budget_reports_omitted_items(self):
        sources = [
            source(
                str(i),
                "Python " * 150,
                conversation=str(i),
            )
            for i in range(20)
        ]

        result = retrieve(
            sources,
            {
                "queries": ["Python"],
                "broad": False,
            },
            budget=1500,
        )

        self.assertGreater(
            result.report["omitted_by_context_budget"],
            0,
        )

        self.assertLessEqual(
            result.report["context_bytes"],
            1500,
        )


if __name__ == "__main__":
    unittest.main()