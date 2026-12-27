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

    def test_only_rules_that_send_inputs_to_a_missing_answer_are_dropped(self):
        gone = ["If no category fits, use 'other'.", "Choose other if nothing fits.", "Assign it to the other category.", "Put the message in other, even when it is long.", "Use other rather than billing for spam.",
                "Label it as unclear.", "If unsure, choose none of these.", "Choose none of the above.", "Pick unclear or unknown.", "Pick 'other' after ruling out the rest."]
        kept = ["Put unclear messages in billing.", "Classify unknown charges as billing.", "Choose delivery for topics such as other people's parcels.", "Put unclear or unknown charges in billing.", "Sort unknown-sender messages into delivery.",
                "Use other clues, such as the sender, to decide.", "Choose billing for vague words such as 'other'.", "Never choose an answer other than billing or delivery.", "If it is unclear, choose billing."]
        self.assertEqual(plan.tidy(task("billing", "delivery", rules=gone + kept), "billing or delivery")["rules"], kept)
        self.assertEqual(plan.tidy(task("billing", "delivery", "other", rules=gone[:5]), "sort my mail")["rules"], gone[:5])


if __name__ == "__main__":
    unittest.main()
