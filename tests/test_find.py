import http.client
import json
import unittest
from unittest import mock

from local_decider import examples, find

TASK = {"input_is": "a message to a shop", "written_by": "customers", "option_is": "a reply", "questions": [{"id": "q", "type": "choice", "instructions": "Which team?", "options": [{"name": "billing", "meaning": "m"}, {"name": "delivery", "meaning": "m"}]}]}


class FindTest(unittest.TestCase):
    def test_a_dataset_with_a_missing_answer_is_kept(self):
        d = lambda i, **a: {"id": i, "answers": a}
        plain, spam = [d(str(i), no=1.0) for i in range(6)], d("spam", yes=.5, no=.5)
        self.assertEqual([x["id"] for x in find.cover(plain, plain + [spam], ["yes", "no"])], ["0", "1", "2", "3", "4", "spam"])
        self.assertEqual(len(find.cover(plain[:2], plain[:3], ["yes", "no"])), 2)
        rare = [d(f"rare{i}", **{f"n{i}": 1.0}) for i in range(12)]
        for many, ids in ((5, ["0", "1", "2", *(f"rare{i}" for i in range(5))]), (12, ["0", *(f"rare{i}" for i in range(7))])):       # the best one always stays
            self.assertEqual([x["id"] for x in find.cover(plain, plain + rare, ["no", *(f"n{i}" for i in range(many))])], ids)

    def test_private_words_never_leave(self):
        said = "Sort mail to Brightwell's inbox at help@brightwell.co.uk. It goes to Dave or billing. We also read YouTube comments, order no 4411."
        private = find.private_words(said)
        self.assertLessEqual({"brightwell", "dave", "4411"}, private)
        self.assertFalse({"youtube", "billing", "comments"} & private)
        teacher = mock.Mock(ask=lambda *a: {"searches": ["brightwell complaints", "Customer Complaints", "shop reviews", "dave mail", "support tickets 4411", "youtube comments"]})
        self.assertEqual(find.terms(teacher, TASK, said, 1, print), ["customer complaints", "shop reviews", "support tickets", "youtube comments"])

    def test_a_name_at_the_start_or_with_a_hyphen_is_private_too(self):
        plan = "a customer email to a shop, or a review of a film"
        for said in ("Brightwell gets many emails. Sort them.", "Sort mail to Brightwell-Shop.", "Sort these: Brightwell mail or other mail"):
            private = find.private_words(said, plan)
            self.assertIn("brightwell", private, said)
            self.assertFalse({"shop", "emails", "mail"} & private, said)
        self.assertFalse(find.private_words("Customer emails: which are urgent? Reviews are not.", plan) & {"customer", "emails", "reviews"})      # ordinary words may still be searched for
        teacher = mock.Mock(ask=lambda *a: {"searches": ["brightwell complaints", "customer emails", "shop reviews", "support tickets"]})
        self.assertEqual(find.terms(teacher, TASK, "Brightwell gets many emails. Sort them.", 1, print), ["customer emails", "shop reviews", "support tickets"])

    def test_only_open_english_datasets(self):
        d = lambda name, *tags, **more: {"id": name, "tags": list(tags), "downloads": 5, **more}
        listed = [d("a/ok", "license:mit", "language:en"), d("a/none", "language:en"), d("a/noncommercial", "license:cc-by-nc-4.0"), d("a/unknown", "license:unknown"), d("a/gated", "license:mit", gated="auto"),
                  d("a/french", "license:mit", "language:fr"), d("a/mixed", "license:mit", "license:other"), d("a/alike", "license:cc-by-sa-4.0")]
        with mock.patch.object(find, "get", lambda url, **q: listed):
            self.assertEqual({x["id"] for x in find.search(["x"])}, {"a/ok", "a/alike"})

    def test_contact_details_are_replaced(self):
        text = "Mail jo.bloggs@corp.co.uk or call +44 7911 123456, see https://corp.co.uk/jo?id=9 or ask @jobloggs. Paid £2000 on 12/05/2024 at 10:30. Card 4111 1111 1111 1111, order 99887766."
        out = find.scrub(text)
        for private in ("jo.bloggs", "corp", "7911", "123456", "4111", "99887766", "@jobloggs"):
            self.assertNotIn(private, out)
        for kept in ("£2000", "10:30", "@example.com", "Card ", "order "):
            self.assertIn(kept, out)
        self.assertEqual(find.scrub(text), out)     # the same every time, so a resumed run matches

    def test_dates_are_not_telephone_numbers(self):
        for kept in ("I paid on 2024-05-12.", "from 1999-12-31 to (2024-05-12)", "2024-05-12 14:30:05 or 2024-05-12, 9:15", "2024-05-12"):
            self.assertEqual(find.scrub(kept), kept)
        for number in ("2024-13-12", "2024-05-32", "2024-05-12-7781", "2024-05-12 5678", "2024-05-12 - 5678", "2024-05-12 555 1234", "+2024-05-12", "555-2024-05-12", "2024 05 12", "1234-05-12", "020-7946-0958", "078-05-1120"):
            self.assertNotIn(number, find.scrub(f"It is {number} here"))
        self.assertNotIn("7946", find.scrub("On 2024-05-12, call 020 7946 0958"))

    def test_names_are_replaced_everywhere(self):
        strict = mock.Mock(spec=["ask"], ask=lambda *a: {"1": ["Mary Whitlock", "the"], "2": []})
        plain = mock.Mock(spec=["ask", "plain"], plain=lambda *a: "1 | Mary Whitlock | the\nfinished")
        lost = mock.Mock(spec=["ask", "plain"], plain=lambda *a: "Sure, here", ask=strict.ask)      # an answer that isn't finished doesn't count as "none"
        for teacher in (strict, plain, lost):
            rows = find.hide_names(teacher, [{"text": "I am Mary Whitlock and the bill is wrong", "options": ["Mary Whitlock is right", "She is not"]}, {"text": "Hi"}], 1, print)
            self.assertNotIn("Whitlock", json.dumps(rows))
            self.assertIn("and the bill is wrong", rows[0]["text"])
        teacher = mock.Mock(spec=["ask", "plain"], plain=lambda *a: "1 | Mary Whitlock | 12 Oak Street\nfinished")
        rows = find.hide_names(teacher, [{"text": "Send it to Mary\nWhitlock, 12 Oak\n\nStreet please.\nMary Whitlocks and 112 Oak Street stay"}], 1, print)
        self.assertRegex(rows[0]["text"], r"(?i)^Send it to \w+ \w+, \d+ Mill Road please\.\nMary Whitlocks and 112 Oak Street stay$")

    def test_options_are_cleaned_too(self):
        page = {"num_rows_total": 1, "rows": [{"row": {"q": "how do I reach the owner of the shop?", "a0": "Mail jo.bloggs@corp.co.uk or call +44 7911 123456", "a1": "Ask in the shop"}}]}
        with mock.patch.object(find, "get", lambda *a, **k: page):
            rows = find.pool([{"id": "x", "config": "c", "split": "s", "fields": ["q"], "options": ["a0", "a1"]}], 5, 1)
        self.assertRegex(rows[0]["options"][0], r"^Mail \w+@example\.com or call \+\d\d \d{4} \d{6}$")
        self.assertNotRegex(rows[0]["options"][0], "7911|123456")
        self.assertEqual(rows[0]["options"][1], "Ask in the shop")
        page["rows"][0]["row"].update(a0="1939-1945", a1="75000")       # answers, although they look like telephone numbers
        with mock.patch.object(find, "get", lambda *a, **k: page):
            self.assertEqual(find.pool([{"id": "x", "config": "c", "split": "s", "fields": ["q"], "options": ["a0", "a1"]}], 5, 1)[0]["options"], ["1939-1945", "75000"])
        people, asked = ["Priya", "Wanda", "Igor", "Bella", "Omar", "Greta"], []
        teacher = mock.Mock(spec=["ask", "plain"], plain=lambda prompt, *a: asked.append(prompt) or f"1 | {' | '.join(people)}\nfinished")
        for seed in range(20):
            rows = find.hide_names(teacher, [{"text": "Who wrote this?", "options": list(people)}], seed, print)
            self.assertFalse(set(people) & set(rows[0]["options"]))
            self.assertEqual(len(set(rows[0]["options"])), len(people))
        self.assertIn("[1] Who wrote this? / Priya / Wanda", asked[0])

    def test_numbered_lines(self):
        for said, meant in (("1. first\n2.\n3. third", {1: "first", 3: "third"}), ("1. My order is late.\n3 weeks ago I paid.\n2. b\n3. c\n2 days", {1: "My order is late.", 2: "b", 3: "c"}),
                            ("1.\nfirst\n\n2. \n\n- 3: 5 boxes", {1: "first", 3: "5 boxes"}), ("1 yes\n2\n3 no\r\n", {1: "yes", 3: "no"}), ("1.\n   first\n2.\n  - second", {1: "first", 2: "- second"})):
            self.assertEqual(examples.numbered(said), meant)

    def test_text_is_cleaned(self):
        self.assertEqual(find.tidy("<p>It&#39;s\u202e  fine</p>\x00"), "It's fine")
        self.assertIsNone(find.tidy("x" * 9000))
        self.assertIsNone(find.tidy(3))
        self.assertTrue(find.english("where is my parcel"))
        for text in ("redstone comparator help", "best sicilian lines", "who is Van der Waals", "Los Angeles weather"):
            self.assertTrue(find.english(text), text)
        for text in ("Missä Mantšuria sijaitsee?", "Milloin Ivan Mazepa syntyi?", "Muito bom", "Wie bereitet man Garnelen vor?", "Comment préparer la soupe?"):       # too short to count the English words in it
            self.assertFalse(find.english(text), text)
        self.assertFalse(find.english("Где моя посылка"))
        self.assertFalse(find.english("Hallo ich habe leider immer noch kein Paket von euch bekommen und warte seit drei Wochen"))

    def test_finds_the_options_of_a_row(self):
        self.assertEqual(find.option_fields({"q": "x", "answer0": "a", "answer1": "b", "answer2": "c"}), {"answer": ["answer0", "answer1", "answer2"]})
        self.assertEqual(find.option_fields({"choices": {"label": ["A", "B"], "text": ["yes", "no"]}, "tags": ["one"]}), {"choices": ["choices"]})
        self.assertEqual(find.options_of({"choices": {"label": ["A", "B"], "text": ["yes", "no"]}}, ["choices"]), ["yes", "no"])
        self.assertEqual(find.options_of({"a0": "p", "a1": "q"}, ["a0", "a1"]), ["p", "q"])

    def test_no_connection_is_told_apart_from_no_dataset(self):
        def fail(*a, **k):
            raise OSError("no route")
        with mock.patch.object(find.time, "sleep"), mock.patch.object(find.urllib.request, "urlopen", fail):
            with self.assertRaises(find.Offline):
                find.get(find.HUB, search="x")

    def test_one_slow_or_broken_dataset_does_not_end_the_search(self):
        for problem in (TimeoutError("The read operation timed out"), http.client.IncompleteRead(b"{")):
            reply = mock.MagicMock()
            reply.__enter__.return_value.read.side_effect = problem
            with mock.patch.object(find.time, "sleep"), mock.patch.object(find.urllib.request, "urlopen", return_value=reply):
                self.assertIsNone(find.get(find.ROWS + "/rows", dataset="x"))


if __name__ == "__main__":
    unittest.main()
