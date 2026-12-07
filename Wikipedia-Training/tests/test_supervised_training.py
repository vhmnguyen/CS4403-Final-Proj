import unittest

from training.train_closed_book import supervised_rows


class Tokenizer:
    eos_token_id = 99

    def apply_chat_template(self, messages, **kwargs):
        return [int(message["content"]) for message in messages] + [90]

    def __call__(self, reply, *, add_special_tokens):
        return {"input_ids": [int(reply)]}


class SupervisedTrainingTests(unittest.TestCase):
    def test_each_assistant_turn_has_its_own_target(self):
        messages = [
            {"role": role, "content": str(index)}
            for index, role in enumerate(("user", "assistant", "user", "assistant"), 1)
        ]

        self.assertEqual(list(supervised_rows(Tokenizer(), [{"messages": messages}])), [
            {"input_ids": [1, 90, 2, 99], "labels": [-100, -100, 2, 99]},
            {"input_ids": [1, 2, 3, 90, 4, 99], "labels": [-100, -100, -100, -100, 4, 99]},
        ])
