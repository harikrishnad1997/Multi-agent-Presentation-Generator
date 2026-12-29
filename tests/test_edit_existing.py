"""Editing a finished deck. The model is stubbed, so no key or network is needed.

Run: python -m unittest discover tests
"""
import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from pydantic import BaseModel

os.environ["PRESENTATION_OPIK"] = "off"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from presentation_generator import comments as c  # noqa: E402
from presentation_generator import graph as g  # noqa: E402
from presentation_generator.models import ChartSpec, Deck, Outline, SlideContent  # noqa: E402

TITLES = ["Apple", "Brick", "Cloud Pricing", "Delta", "Ember", "Flint", "Grape", "Conclusion"]
CHART = dict(chart_type="bar", title="C", labels=["a", "b"], values=[1, 2], source_note="Illustrative")


def make_deck() -> Deck:
    slides = [SlideContent(number=i, title=t, bullets=[f"{t} {x}" for x in "xyz"], notes="n")
              for i, t in enumerate(TITLES, 1)]
    slides[1].chart = ChartSpec(**CHART)
    slides[4].chart = ChartSpec(**CHART)
    slides[3].image_file, slides[3].image_source = "images/slide_04.png", "Wiki image — https://w.org/i"
    refs = [f"Source {i} — https://e.org/{i}" for i in range(7)] + ["Wiki image — https://w.org/i"]
    slides.append(SlideContent(number=9, title="References (1 of 2)", bullets=refs[:6], notes="n"))
    slides.append(SlideContent(number=10, title="References (2 of 2)", bullets=refs[6:], notes="n"))
    return Deck(title="Deck", slides=slides)


class StubbedModel(unittest.TestCase):
    def setUp(self):
        self.sent, self.plans, self.users = [], [], []
        self.reply = lambda slides: slides
        for target in (c, g):
            for name, fake in (("get_llm", lambda *a: None), ("_chat_json", self.chat)):
                patch = mock.patch.object(target, name, fake)
                patch.start()
                self.addCleanup(patch.stop)

    def chat(self, llm, system, user):
        if system.startswith("You plan"):
            self.plans.append(user)
            n = int(re.search(r"exactly (\d+) new", system).group(1))
            return {"slides": [{"number": i, "title": f"New {i}", "brief": "b", "key_points": []} for i in range(n)]}
        if system.startswith("You write one"):
            title = re.search(r"Your slide #\d+: (.*)", user).group(1)
            return {"number": 1, "title": title, "bullets": ["p", "q", "r"], "notes": "n", "chart": None}
        self.users.append(user)
        slides = json.loads(user.split("Slides to edit:\n")[1])
        self.sent.append([s["number"] for s in slides])
        return {"slides": self.reply(slides)}

    def edit(self, text, **kw):
        self.sent, self.plans, self.users = [], [], []
        return c.edit_existing(make_deck(), Outline(title="Deck", slides=[]), c.parse_comments(text=text), None, **kw)


class EditTest(StubbedModel):
    def titles(self, text, **kw):
        return [s.title for s in self.edit(text, **kw).slides if not s.title.startswith("References")]

    def without(self, *numbers):
        return [t for i, t in enumerate(TITLES, 1) if i not in numbers]

    def test_drops(self):
        for text, gone in {
            "Drop slide 3": [3], "Remove slide 3": [3], "delete slide 3, it repeats slide 5": [3],
            "Slide 3: drop this slide": [3], "Slide 3: remove": [3], "Slide 3: delete it, it repeats slide 5": [3],
            "Drop slides 3 and 5": [3, 5], "Remove slides 3-5": [3, 4, 5], "Drop slide 3. Drop slide 5.": [3, 5],
            "Drop slide 3\nDrop slide 5": [3, 5], "Remove the pricing slide": [3], "Delete the slide about pricing": [3],
        }.items():
            with self.subTest(text):
                self.assertEqual(self.titles(text), self.without(*gone))
                self.assertEqual(self.sent, [])  # nothing left for the model to touch

    def test_not_drops(self):
        for text in ("Slide 5: drop 2 bullets", "Slide 5: drop the last bullet", "Remove slide 3's second bullet",
                     "Remove slide 3 bullets", "Don't drop slide 3", "Don\u2019t remove slide 3, shorten it",
                     "Slide 5: delete and rewrite the bullets", "Remove slide 3 and 4 titles",
                     "Remove cloud from the pricing slide"):
            with self.subTest(text):
                self.assertEqual(self.titles(text), TITLES)

    def test_drop_with_another_request_uses_original_numbers(self):
        self.assertEqual(self.titles("Drop slide 3 and shorten slide 4"), self.without(3))
        self.assertEqual(self.sent, [[4]])

    def test_history_is_not_replayed(self):
        self.assertEqual(self.titles("Slide 4: shorten", context="User: Drop slide 1\nUser: Add a slide about x"), TITLES)
        self.assertEqual(self.sent, [[4]])
        self.assertEqual(self.plans, [])
        self.assertIn("Drop slide 1", self.users[0])

    def test_only_named_slides_change(self):
        self.reply = lambda slides: [{**s, "bullets": ["short"]} for s in slides]
        for text in ("Slide 4: shorten", "Make slide 4 more concise"):
            before, after = make_deck().slides[:8], self.edit(text).slides[:8]
            self.assertEqual([a.number for a, b in zip(after, before) if a != b], [4])
        self.edit("Make every slide shorter")
        self.assertEqual(sum(self.sent, []), list(range(1, 9)))  # references stay out of it

    def test_slide_lost_by_model_is_kept_unless_asked(self):
        self.reply = lambda slides: [s for s in slides if s["title"] != "Delta"]
        self.assertEqual(self.titles("overall: tighten the wording"), TITLES)
        self.assertEqual(self.titles("Merge slides 4 and 5"), self.without(4))

    def test_reorder(self):
        self.reply = lambda slides: slides[1:7] + slides[:1] + slides[7:]
        self.assertEqual(self.titles("Move slide 1 after slide 7"), TITLES[1:7] + ["Apple", "Conclusion"])

    def test_retitled_slide_keeps_chart_and_image(self):
        self.reply = lambda slides: [{**s, "title": s["title"] + " v2", "chart": None} for s in slides]
        deck = self.edit("overall: better titles")
        self.assertEqual(deck.slides[1].title, "Brick v2")
        self.assertIsNotNone(deck.slides[1].chart)
        self.assertEqual(deck.slides[3].image_file, "images/slide_04.png")

    def test_adds(self):
        self.assertEqual(self.titles("Add a slide about budgets"), TITLES[:-1] + ["New 0", "Conclusion"])
        self.assertIn("Add a slide about budgets", self.plans[0])
        self.assertEqual(self.titles("Add a slide about budgets after slide 2"), TITLES[:2] + ["New 0"] + TITLES[2:])
        self.assertEqual(self.titles("Slide 2: insert a slide before this on budgets"), ["Apple", "New 0"] + TITLES[1:])
        self.assertEqual(self.titles("Add two slides about budgets"), TITLES[:-1] + ["New 0", "New 1", "Conclusion"])
        self.assertEqual(self.titles("Add a slide about budgets after slide 3\nDrop slide 3"),
                         ["Apple", "Brick", "New 0"] + TITLES[3:])
        self.edit("Add a slide about x", source_material="FACTS")
        self.assertIn("FACTS", self.plans[0])

    def test_add_that_is_an_edit(self):
        self.assertEqual(self.titles("Add a timeline chart to slide 3"), TITLES)
        self.assertEqual((self.plans, self.sent), ([], [[3]]))
        self.assertEqual(self.titles("Add a slide about cloud pricing"), TITLES)
        self.assertEqual((self.plans, self.sent), ([], [[3]]))

    def test_chart_removal(self):
        def charts(text):
            return [s.number for s in self.edit(text).slides if s.chart]
        for text in ("Slide 2: remove the chart", "Remove the chart from slide 2", "Slide 2: drop the bar chart and shorten"):
            with self.subTest(text):
                self.assertEqual(charts(text), [5])
        self.assertEqual(charts("Remove all charts"), [])
        self.assertEqual(charts("Remove all charts on slide 2"), [5])
        for text in ("Slide 2: remove the chart title", "Slide 2: shorten", "Remove all charts except slide 2"):
            with self.subTest(text):
                self.assertEqual(charts(text), [2, 5])

    def test_chart_change(self):
        line = {**CHART, "chart_type": "line", "source_note": ""}
        self.reply = lambda slides: [{**s, "chart": line} for s in slides]
        chart = self.edit("Slide 2: make it a line chart").slides[1].chart
        self.assertEqual((chart.chart_type, chart.source_note), ("line", "Illustrative"))
        self.assertIsNone(self.edit("Slide 1: shorten").slides[0].chart)  # nobody asked for one

    def test_edits_are_deterministic_and_new_slides_are_not(self):
        class Model(BaseModel):
            temperature: float = 0.7

        seen = {}

        def chat(llm, system, user):
            seen[system.split(" presentation")[0]] = llm.temperature
            return self.chat(llm, system, user)

        with mock.patch.object(c, "get_llm", lambda *a: Model()), mock.patch.object(g, "get_llm", lambda *a: Model()), \
                mock.patch.object(c, "_chat_json", chat), mock.patch.object(g, "_chat_json", chat):
            self.edit("Slide 4: drop 2 bullets\nAdd a slide about budgets")
        self.assertEqual(sorted(seen.values()), [0, 0.7, 0.7])
        self.assertEqual(seen["You edit slides of a finished"], 0)

    def test_bullet_count_is_spelled_out(self):
        for text in ("Slide 4: drop 2 bullets", "Remove the last two bullets from slide 4", "Slide 4: remove 2 weak points"):
            with self.subTest(text):
                self.edit(text)
                self.assertIn("slide 4 has 3 bullets, so return exactly 1", self.users[0])
        for text in ("Slide 4: drop 5 bullets", "Slide 4: shorten the 2 bullets", "Slide 4: drop the last bullet"):
            with self.subTest(text):
                self.edit(text)
                self.assertNotIn("return exactly", self.users[0])

    def test_references(self):
        deck = self.edit("Slide 1: shorten")
        self.assertEqual([s.title for s in deck.slides[-3:]], ["Conclusion", "References (1 of 2)", "References (2 of 2)"])
        self.assertEqual([b for s in deck.slides[-2:] for b in s.bullets],
                         [b for s in make_deck().slides[-2:] for b in s.bullets])
        for text in ("Drop slide 4", "Slide 4: remove the image"):  # its attribution goes with it
            self.assertNotIn("Wiki image", str([s.bullets for s in self.edit(text).slides]))
        self.assertEqual(len(self.edit("Remove the references slides").slides), 9)  # the image credit remains

    def test_bad_requests_fail(self):
        with self.assertRaisesRegex(ValueError, "no slide 40"):
            self.edit("Slide 40: shorten")
        self.reply = lambda slides: []
        with self.assertRaises(RuntimeError):
            self.edit("Slide 4: shorten")


class FileTest(unittest.TestCase):
    def test_images_are_carried_over(self):
        with tempfile.TemporaryDirectory() as tmp:
            old, new = Path(tmp, "old"), Path(tmp, "new")
            (old / "images").mkdir(parents=True)
            (old / "images/slide_04.png").write_bytes(b"png")
            deck = make_deck()
            deck.slides[4].image_file = "../../secret.png"
            c._carry_images(deck, old, new)
            self.assertEqual((new / "images/slide_04.png").read_bytes(), b"png")
            self.assertIsNone(deck.slides[4].image_file)
            c._carry_images(deck, old, old)  # in place
            self.assertTrue(deck.slides[3].image_file)


class BuildCommentsTest(StubbedModel):
    """Comments during a build still go through the flow editor."""

    def test_build_comments(self):
        with mock.patch.object(c, "edit_deck", lambda o, slides, *a, **k: Deck(title="Deck", slides=slides)):
            deck = make_deck()
            deck.slides = deck.slides[:8]
            out = c.apply_comments(deck, Outline(title="Deck", slides=[]), c.parse_comments(
                text="Slide 5: drop 2 bullets\nRemove slide 3\nSlide 2: remove the chart\nAdd a slide about budgets"), None)
        self.assertEqual([s.title for s in out.slides], ["Apple", "Brick", "Delta", "Ember", "Flint", "Grape", "New 0", "Conclusion"])
        self.assertEqual([s.number for s in out.slides if s.chart], [4])


if __name__ == "__main__":
    unittest.main()
