import unittest

from training.closed_book_data import validate_evaluation
from training.compare_closed_book import promotion_decision
from training.scoring import evaluate, matches_turn


class ClosedBookTests(unittest.TestCase):
    def test_answer_with_a_conflicting_color_is_incorrect(self):
        turn = {"expected": ["blue"], "conflicts": ["red", "reddish"]}
        self.assertTrue(matches_turn(turn, "Its surface is blue."))
        self.assertFalse(matches_turn(turn, "It is red, though it might look blue."))
        self.assertFalse(matches_turn(turn, "A bluebird."))

    def test_expected_answer_must_be_affirmed(self):
        color = {"expected": ["blue"], "conflicts": []}
        surface = {"expected": ["panel"], "conflicts": []}
        self.assertFalse(matches_turn(color, "Mars's surface is not blue."))
        self.assertFalse(matches_turn(color, "Blue is not its color."))
        self.assertTrue(matches_turn(color, "Not only is it blue, it is bright."))
        self.assertFalse(matches_turn(surface, "It was painted on canvas rather than on a panel."))
        self.assertTrue(matches_turn(surface, "It was painted on a panel rather than on canvas."))
        self.assertTrue(matches_turn(surface, "It was painted not on canvas but on a panel."))

    def test_article_answers_need_every_detail_and_accept_alternative_phrasing(self):
        turn = {
            "expected": ["100 km", "100 kilometers"],
            "required": [["von Kármán", "von Karman"]],
            "conflicts": [],
        }
        self.assertTrue(matches_turn(turn, "Named for von Karman, the line is 100 kilometers up."))
        self.assertFalse(matches_turn(turn, "It is 100 km above Earth."))
        self.assertFalse(matches_turn(turn, "It is named for von Kármán."))

    def test_next_turn_uses_the_generated_reply(self):
        rows = [{
            "id": "hello-follow-up",
            "group": "conversation",
            "turns": [
                {"question": "hello", "expected": ["hello"], "conflicts": []},
                {"question": "what do you mean?", "expected": ["help"], "conflicts": []},
            ],
        }]

        def generate(histories):
            (history,) = histories
            if len(history) == 1:
                return ["Hello! Do you have a question?"]
            self.assertEqual(history[1], {"role": "assistant", "content": "Hello! Do you have a question?"})
            return ["I'm offering to help."]

        self.assertEqual(evaluate(rows, generate)["scores"]["conversation"], {"correct": 1, "total": 1})

    def test_batched_dialogues_keep_their_answers_separate(self):
        rows = [
            {"id": name, "group": "chat", "turns": [{"question": name, "expected": [name], "conflicts": []}]}
            for name in ("apple", "banana", "cherry")
        ]
        def generate(histories):
            return [history[-1]["content"] for history in histories]

        self.assertEqual(evaluate(rows, generate, batch_size=2)["scores"]["chat"], {"correct": 3, "total": 3})

    def test_frozen_questions_cannot_appear_in_training_history(self):
        training = [{"messages": [{"role": "user", "content": "What  color?"}]}]
        test = [{
            "id": "test-color",
            "group": "edited",
            "turns": [{"question": "what color!", "expected": ["blue"], "conflicts": []}],
        }]
        with self.assertRaisesRegex(ValueError, "Test questions appear"):
            validate_evaluation(training, [], test)

    def test_frozen_article_questions_report_as_article_only(self):
        rows = [{
            "id": "article-case",
            "group": "unseen_articles",
            "turns": [{"question": "What color?", "expected": ["blue"], "conflicts": []}],
        }]
        report = evaluate(rows, lambda _: ["blue"])
        self.assertEqual(report["scores"], {"article_only": {"correct": 1, "total": 1}})
        self.assertEqual(report["predictions"][0]["group"], "article_only")


class PromotionTests(unittest.TestCase):
    rows = [
        {"id": case, "group": group, "turns": [{"question": case, "expected": ["pass"], "conflicts": []}]}
        for case, group in (
            ("test-mars-dust", "edited"), ("other-edit", "edited"), ("third-edit", "edited"), ("control", "chat")
        )
    ]

    def report(self, correct):
        return evaluate(
            self.rows, lambda batch: ["pass" if messages[-1]["content"] in correct else "fail" for messages in batch]
        )

    def test_gains_promote_when_groups_and_priority_cases_hold(self):
        baseline = self.report({"test-mars-dust", "control"})
        candidate = self.report({"test-mars-dust", "other-edit", "control"})
        self.assertTrue(promotion_decision(baseline, candidate)["promote"])
        self.assertFalse(promotion_decision(baseline, baseline)["promote"])

    def test_gains_cannot_offset_a_group_regression(self):
        baseline = self.report({"test-mars-dust", "control"})
        candidate = self.report({"test-mars-dust", "other-edit", "third-edit"})
        decision = promotion_decision(baseline, candidate)
        self.assertFalse(decision["promote"])
        self.assertEqual(decision["regressed_groups"], ["chat"])

    def test_gains_cannot_offset_a_priority_case_regression(self):
        baseline = self.report({"test-mars-dust", "control"})
        candidate = self.report({"other-edit", "third-edit", "control"})
        decision = promotion_decision(baseline, candidate)
        self.assertFalse(decision["promote"])
        self.assertEqual(decision["lost_priority_cases"], ["test-mars-dust"])

    def test_a_higher_pair_score_cannot_offset_lost_preserved_facts(self):
        rows = [
            {
                "id": name,
                "group": "paired_edits",
                "turns": [
                    {"question": f"Edited {name}?", "expected": ["blue"], "conflicts": ["red"]},
                    {"question": f"Preserved {name}?", "expected": ["pass"], "conflicts": []},
                ],
            }
            for name in ("one", "two")
        ]
        previous = iter(("red", "red", "pass", "pass"))
        current = iter(("blue", "blue", "pass", "fail"))
        baseline = evaluate(rows, lambda batch: [next(previous) for _ in batch], batch_size=2)
        candidate = evaluate(rows, lambda batch: [next(current) for _ in batch], batch_size=2)
        decision = promotion_decision(baseline, candidate)
        self.assertEqual(decision["deltas"]["paired_edits"], 1)
        self.assertEqual(decision["paired_preserved_delta"], -1)
        self.assertFalse(decision["promote"])

    def test_comparison_rejects_different_required_details(self):
        baseline = self.report({"test-mars-dust"})
        candidate = self.report({"test-mars-dust"})
        candidate["predictions"][0]["turns"][0]["required"] = [["an additional detail"]]
        with self.assertRaisesRegex(ValueError, "same questions and scoring rules"):
            promotion_decision(baseline, candidate)
