import unittest

from local_decider import ask, plan


def task(*names, rules=()):
    return {"questions": [{"id": "q", "type": "choice", "instructions": "Which?", "options": [{"name": n, "meaning": "m"} for n in names]}], "rules": list(rules)}


class PlanTest(unittest.TestCase):
    def test_only_the_persons_own_words_count_as_typed(self):
        answers = [{"question": "Which kinds?", "answer": "by urgency"}, {"question": "Who reads it?", "answer": "my team"}]
        for sentence in ("Sort my mail", "Sort my mail.\n\nInto these:\n- billing\n- returns"):
            self.assertEqual(plan.typed(sentence).split(), sentence.replace("\n- ", "\n").split())
            self.assertEqual(plan.typed(ask.request(sentence, answers)).split(), (sentence.replace("\n- ", "\n") + " by urgency my team").split())


if __name__ == "__main__":
    unittest.main()
