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

    def test_a_letter_is_not_an_article(self):
        for names, kept in ((("A team", "B team", "C team"), None), (("A levels", "GCSEs", "other"), None), (("Vitamin A tablets", "An iron pill"), ["Vitamin A tablets", "iron pill"]),
                            (("a person", "Place"), ["person", "Place"]), (("A person", "An animal", "Other"), ["person", "animal", "Other"])):
            got = plan.tidy(task(*names, rules=[f"Use '{names[0]}' when unsure."]), "sort these")
            kept = kept or list(names)
            self.assertEqual([o["name"] for o in got["questions"][0]["options"]], kept)
            self.assertEqual(got["rules"], [f"Use '{kept[0]}' when unsure."])


if __name__ == "__main__":
    unittest.main()
