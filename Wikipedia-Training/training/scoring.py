import re
from collections import Counter
from itertools import batched


PAIRED_GROUP = "paired_edits"
ARTICLE_TEST_GROUPS = ("unseen_articles", "article_details", PAIRED_GROUP)
GROUPS = ("edited", *ARTICLE_TEST_GROUPS, "wiki_controls", "chat", "conversation")
SCORE_GROUPS = {"unseen_articles": "article_only"}
NEGATION_BEFORE = re.compile(
    r"\b(?:not(?!\s+(?:only|just|merely)\b)|no|never|without|neither|nor|"
    r"rather\s+than|instead\s+of|as\s+opposed\s+to|\w+n['’]t)"
    r"(?:\s+(?!(?:but|however|yet|whereas)\b)\w+){0,4}\s*$",
    re.IGNORECASE,
)
NEGATION_AFTER = re.compile(
    r"^\s+(?:(?:is|are|was|were)\s+(?:not(?!\s+(?:only|just|merely)\b)|wrong|incorrect|false)"
    r"|(?:isn|aren|wasn|weren)['’]t)\b",
    re.IGNORECASE,
)


def phrase_pattern(phrase):
    return rf"(?<!\w){re.escape(phrase)}(?!\w)"


def phrase_in(text, phrase):
    return re.search(phrase_pattern(phrase), text, re.IGNORECASE) is not None


def affirmed_phrase(text, phrase):
    return any(
        not NEGATION_BEFORE.search(text[:match.start()]) and not NEGATION_AFTER.match(text[match.end():])
        for match in re.finditer(phrase_pattern(phrase), text, re.IGNORECASE)
    )


def has_answer(turn, reply, *, contains=phrase_in):
    return all(
        any(contains(reply, phrase) for phrase in alternatives)
        for alternatives in (turn["expected"], *turn.get("required", ()))
    )


def matches_turn(turn, reply):
    return has_answer(turn, reply, contains=affirmed_phrase) and not any(
        phrase_in(reply, phrase) for phrase in turn["conflicts"]
    )


def evaluate(rows, generate_batch, *, batch_size=1):
    histories = [[] for _ in rows]
    answers = [[] for _ in rows]
    for turn_number in range(max((len(row["turns"]) for row in rows), default=0)):
        active = [index for index, row in enumerate(rows) if turn_number < len(row["turns"])]
        for batch in batched(active, batch_size):
            for index in batch:
                turn = rows[index]["turns"][turn_number]
                histories[index].append({"role": "user", "content": turn["question"]})
            replies = generate_batch([histories[index] for index in batch])
            for index, reply in zip(batch, replies, strict=True):
                turn = rows[index]["turns"][turn_number]
                histories[index].append({"role": "assistant", "content": reply})
                answers[index].append(dict(turn, reply=reply, correct=matches_turn(turn, reply)))

    score = Counter()
    totals = Counter()
    predictions = []
    for row, turns in zip(rows, answers, strict=True):
        correct = all(turn["correct"] for turn in turns)
        totals[row["group"]] += 1
        score[row["group"]] += correct
        group = SCORE_GROUPS.get(row["group"], row["group"])
        predictions.append({"id": row["id"], "group": group, "turns": turns, "correct": correct})
    report = {
        "scores": {
            SCORE_GROUPS.get(group, group): {"correct": score[group], "total": totals[group]}
            for group in GROUPS if totals[group]
        },
        "predictions": predictions,
    }
    pairs = [row for row in predictions if row["group"] == PAIRED_GROUP]
    if pairs:
        report["paired_turn_scores"] = {
            detail: {"correct": sum(row["turns"][index]["correct"] for row in pairs), "total": len(pairs)}
            for index, detail in enumerate(("edited", "preserved"))
        }
    return report


def print_scores(label, report):
    scores = ", ".join(f"{group} {s['correct']}/{s['total']}" for group, s in report["scores"].items())
    print(f"{label}: {scores}", flush=True)
    if "paired_turn_scores" in report:
        detail = ", ".join(
            f"{name} {score['correct']}/{score['total']}" for name, score in report["paired_turn_scores"].items()
        )
        print(f"{label} paired turns: {detail}", flush=True)
