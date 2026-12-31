"""Unit tests for the agent loop, using a fake client in place of Claude."""

import unittest
from types import SimpleNamespace as Fake

from agent import MAX_TURNS, answer_text, cited_rules, run_agent, run_tool
from scoring import CUSTOMERS

CUSTOMER = CUSTOMERS.index[0]


def text_reply(text: str, stop_reason: str = "end_turn", citations: list | None = None) -> Fake:
    """A reply with one text block."""
    block = Fake(type="text", text=text, citations=citations)
    return Fake(stop_reason=stop_reason, content=[block])


def tool_call(name: str, tool_id: str = "t1", **tool_input: object) -> Fake:
    """One tool_use block."""
    return Fake(type="tool_use", id=tool_id, name=name, input=tool_input)


def tool_reply(*calls: Fake) -> Fake:
    """A reply that asks for tools."""
    return Fake(stop_reason="tool_use", content=list(calls))


class FakeClient:
    """Returns prepared replies in order."""

    def __init__(self, *replies: Fake) -> None:
        self.replies = list(replies)
        self.messages = self

    def create(self, **request: object) -> Fake:
        return self.replies.pop(0)


def ask(*replies: Fake) -> tuple[Fake, list[dict]]:
    """Run the agent on prepared replies."""
    messages = [{"role": "user", "content": "question"}]
    return run_agent(FakeClient(*replies), messages), messages


class AgentLoopTest(unittest.TestCase):
    def test_answer_without_tools(self) -> None:
        response, messages = ask(text_reply("Hello"))
        self.assertEqual(answer_text(response), "Hello")
        self.assertEqual([m["role"] for m in messages], ["user", "assistant"])

    def test_parallel_tool_results_go_back_in_one_message(self) -> None:
        calls = tool_reply(
            tool_call("score_customer", "a", customer_id=CUSTOMER),
            tool_call("search_playbook", "b", query="late fee waiver"),
        )
        _, messages = ask(calls, text_reply("Done"))
        results = messages[2]["content"]
        self.assertEqual([r["tool_use_id"] for r in results], ["a", "b"])
        self.assertFalse(any("is_error" in r for r in results))

    def test_tool_error_goes_back_to_claude(self) -> None:
        call = tool_reply(tool_call("score_customer", customer_id="nobody"))
        response, messages = ask(call, text_reply("I can't find that ID"))
        self.assertTrue(messages[2]["content"][0]["is_error"])
        self.assertIn("nobody", messages[2]["content"][0]["content"])
        self.assertEqual(answer_text(response), "I can't find that ID")

    def test_pause_turn_continues(self) -> None:
        response, _ = ask(text_reply("", "pause_turn"), text_reply("Done"))
        self.assertEqual(answer_text(response), "Done")

    def test_failed_stops_raise(self) -> None:
        for reason in ("refusal", "max_tokens", "schema_enforcement_failed"):
            with self.subTest(reason=reason), self.assertRaises(RuntimeError):
                ask(text_reply("partial", reason))

    def test_turn_limit(self) -> None:
        call = tool_reply(tool_call("score_customer", customer_id=CUSTOMER))
        with self.assertRaisesRegex(RuntimeError, f"{MAX_TURNS} turns"):
            ask(*[call] * MAX_TURNS)


class ToolResultTest(unittest.TestCase):
    def test_search_returns_five_citable_blocks(self) -> None:
        blocks = run_tool(tool_call("search_playbook", query="late fee waiver"))["content"]
        self.assertEqual(len(blocks), 5)
        self.assertTrue(all(b["type"] == "search_result" for b in blocks))
        self.assertTrue(all(b["citations"]["enabled"] for b in blocks))
        self.assertIn("BILL-3 Waiving a late fee", [b["title"] for b in blocks])

    def test_unknown_tool_and_empty_query_are_errors(self) -> None:
        self.assertTrue(run_tool(tool_call("delete_customer"))["is_error"])
        self.assertTrue(run_tool(tool_call("search_playbook", query=" "))["is_error"])

    def test_cited_rules_are_unique(self) -> None:
        citations = [Fake(title="DISC-2"), Fake(title="DISC-2"), Fake(title="DISC-6")]
        self.assertEqual(cited_rules(text_reply("x", citations=citations)), ["DISC-2", "DISC-6"])


if __name__ == "__main__":
    unittest.main()
