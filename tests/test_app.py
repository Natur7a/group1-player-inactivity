"""Regression checks for the examples used during the presentation."""
from pathlib import Path
import sys
import unittest

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP))  # Match the import path used by streamlit run.


class PresentationTest(unittest.TestCase):
    def setUp(self):
        self.app = AppTest.from_file(str(APP / "app.py"), default_timeout=30).run()

    def panel(self, css_class):
        self.assertFalse(self.app.exception)
        return next(el.proto.body for el in self.app.get("html")
                    if f'class="{css_class}' in el.proto.body)

    def test_add_round_and_reset(self):
        self.assertIn("0.786", self.panel("result alert"))
        initial = self.app.text_area[0].value
        self.app.text_area[0].set_value(initial + "\n30, 70")
        self.app.button[0].click().run()
        prediction = self.panel("result return")
        self.assertIn("0.736", prediction)
        self.assertIn("71 of 84", prediction)
        self.app.button[1].click().run()
        self.assertEqual(self.app.text_area[0].value, initial)
        self.assertIn("0.786", self.panel("result alert"))

    def test_ninth_round(self):
        self.app.selectbox[0].select("Nine rounds, last at hour 8").run()
        self.assertIn("0.865", self.panel("result alert"))
        self.app.selectbox[0].select("Nine rounds, last at hour 115").run()
        self.assertIn("0.665", self.panel("result return"))

    def test_only_complete_outcomes_enter_the_matrix(self):
        self.app.radio[0].set_value("Sample: test period, Jan–May 2016").run()
        self.assertIn("5,432", self.panel("metrics"))
        matrix = self.panel("matrix")
        self.assertIn("5,131", matrix)
        self.assertIn("0.6582", matrix)
        self.assertIn("149 of 988", self.panel("miss-rates"))
        comparison = next(r for r in self.app.radio if r.label == "Compare groups by")
        comparison.set_value("Late play among busy starters").run()
        rates = self.panel("miss-rates")
        self.assertIn("71 of 84", rates)
        self.assertIn("78 of 904", rates)
        self.assertEqual(matrix, self.panel("matrix"))
