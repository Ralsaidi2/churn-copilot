"""Unit tests for the chat app, using a fake client in place of Claude."""

import os
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from scoring import CUSTOMERS, HISTORICAL_NOTE, score_customer, score_everyone
from test_agent import Fake, FakeClient, text_reply, tool_call, tool_reply

# Customer - first one on a monthly contract
CUSTOMER = CUSTOMERS.index[CUSTOMERS["Contract"] == "Month-to-month"][0]


# Open app - runs it in memory, no browser
def open_app() -> AppTest:
    """The app with nothing selected."""
    return AppTest.from_file("app.py", default_timeout=60).run()


class AppTests(unittest.TestCase):
    # Before each test - set a fake API key and turn tracing off, then undo both after
    def setUp(self) -> None:
        # Tracing off - fake questions stay out of Phoenix
        environment = patch.dict(
            os.environ, {"ANTHROPIC_API_KEY": "fake", "OTEL_SDK_DISABLED": "true"}
        )
        environment.start()
        self.addCleanup(environment.stop)

    # Home screen - lists the top five, and clicking one opens them
    def test_opening_screen_opens_top_customer(self) -> None:
        app = open_app()
        top = list(score_everyone().index[:5])
        self.assertEqual([b.label for b in app.button[:5]], top)
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.selectbox[0].value, top[0])
        self.assertNotIn(HISTORICAL_NOTE, [caption.value for caption in app.caption])

    # Risk card - one card, with the model's score
    def test_customer_panel_shows_model_score(self) -> None:
        app = open_app()
        app.selectbox[0].select(CUSTOMER).run()
        cards = [*app.error, *app.warning, *app.success]
        expected = f"{score_customer(CUSTOMER)['leave_in_100']} in 100"
        self.assertEqual(len(cards), 1)
        self.assertIn(expected, cards[0].value)

    # What-if answer - shows the score card and Claude's text
    def test_answer_shows_what_if_card_and_text(self) -> None:
        # Fake Claude - asks for a what-if, then answers with a citation
        call = tool_call("what_if", customer_id=CUSTOMER, changes={"Contract": "Two year"})
        citation = Fake(title="CON-2 Early termination fee")
        client = FakeClient(tool_reply(call), text_reply("It costs $240", citations=[citation]))
        app = open_app()
        app.selectbox[0].select(CUSTOMER).run()
        # Ask - swap in the fake Claude and send a question
        with patch("anthropic.Anthropic", return_value=client):
            app.chat_input[0].set_value("What if two years?").run()
        # Check - no crash, both scores, and the answer are shown
        self.assertFalse(app.exception)
        self.assertEqual([m.label for m in app.metric], ["Now", "With this change"])
        self.assertIn("It costs \\$240", [m.value for m in app.markdown])

    # New customer - switching clears the chat
    def test_changing_customer_starts_new_chat(self) -> None:
        app = open_app()
        with patch("anthropic.Anthropic", return_value=FakeClient(text_reply("Hello"))):
            app.chat_input[0].set_value("Hi").run()
        self.assertEqual(len(app.session_state.turns), 1)
        app.selectbox[0].select(CUSTOMER).run()
        self.assertEqual(len(app.session_state.turns), 0)

    # Failure - shows an error message and drops the failed question
    def test_failure_shows_message_and_keeps_chat(self) -> None:
        app = open_app()
        client = FakeClient(text_reply("", "refusal"))
        with patch("anthropic.Anthropic", return_value=client), self.assertLogs(level="ERROR"):
            app.chat_input[0].set_value("Hi").run()
        self.assertIn("Something went wrong", app.error[-1].value)
        self.assertEqual(app.session_state.messages, [])

    # Historical note - shown on both pages
    def test_both_pages_say_customers_are_historical(self) -> None:
        self.assertIn("561 of these 2,113", HISTORICAL_NOTE)
        for file in ("app.py", "customer_data.py"):
            page = AppTest.from_file(file, default_timeout=60).run()
            self.assertIn(HISTORICAL_NOTE, [caption.value for caption in page.caption])

    # Data page - lists everyone, hides the outcome, and searches by ID
    def test_data_page_search(self) -> None:
        page = AppTest.from_file("customer_data.py", default_timeout=60).run()
        self.assertEqual(len(page.dataframe[0].value), len(CUSTOMERS))
        self.assertNotIn("Churn", page.dataframe[0].value.columns)
        # Search - lowercase ID finds one customer, unknown ID finds none
        for search, expected in [(CUSTOMER.lower(), [CUSTOMER]), ("no such id", [])]:
            page.text_input[0].set_value(search).run()
            self.assertEqual(list(page.dataframe[0].value.index), expected)
        self.assertFalse(page.exception)


if __name__ == "__main__":
    unittest.main()
