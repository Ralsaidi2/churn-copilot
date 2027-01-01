"""Retention copilot: agent loop built without a framework, with three read-only tools."""

import json
from collections.abc import Callable

import anthropic
from anthropic.types import Message, ToolUseBlock
from opentelemetry import trace

from scoring import CHANGEABLE, CUSTOMERS, score_customer, what_if
from search import search_playbook

MODEL = "claude-opus-5-6"
MAX_TOKENS = 16000
MAX_TURNS = 8

# Tracer - records steps when tracing is on, does nothing when it is off
TRACER = trace.get_tracer("agent")

SYSTEM_PROMPT = """You help account managers at Larkline Telecom, a fictional company, keep customers.
They are busy and not technical.

Selected customer
- A message can start with the selected customer's ID. "They" then means that customer.
- Their risk and main drivers are already on screen, so do not repeat them unless asked.

Churn risk
- Every risk number comes from score_customer or what_if. Never estimate one yourself.
- Say it as "45 in 100 similar customers leave". Do not use statistical terms.
- Drivers and what-if scores are patterns in past data. Never say a change or an offer will lower
  churn. Call what-if results model estimates.
- If you need a customer ID and do not have one, ask for it.

Playbook
- Every offer, limit, fee, or policy comes from search_playbook. Never rely on memory.
- Search with the playbook's own kind of wording, such as "retention discount approval limit".
  If the results do not answer the question, search again with different words.
- Check that the customer meets each rule before you suggest an offer. If a fact you need is
  missing, say which one.
- If the playbook has no answer after you search, say "The playbook doesn't cover this." Do not guess.

Answers
- Lead with the answer. Answer only what was asked, in about 60 words.
- Leave out related rules and side notes. If one could change the answer, name it in a few words.
  Otherwise offer to say more.
- Write numbers exactly as the playbook does, such as "25%", not "a quarter".
- Name the rule you used, such as DISC-2.
- Risk scores are internal. Leave them out of anything written for the customer."""

# Allowed values - taken from the data, so the schema and the model agree
CHANGE_OPTIONS = {
    variable: {"type": "string", "enum": list(CUSTOMERS[variable].cat.categories)}
    for variable in CHANGEABLE
}

TOOLS = [
    {
        "name": "score_customer",
        "description": "Get one customer's churn risk from the model, what raises or lowers it "
        "(strongest first), and their account profile.",
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "customer_id": {"type": "string", "description": "For example 1452-KIOVK"}
            },
            "required": ["customer_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "what_if",
        "description": "Get the model's risk estimate for a customer if their contract, payment "
        "method, or services were different. Include only what changes. It cannot score discounts or prices.",
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "customer_id": {"type": "string"},
                "changes": {
                    "type": "object",
                    "properties": CHANGE_OPTIONS,
                    "required": [],
                    "additionalProperties": False,
                },
            },
            "required": ["customer_id", "changes"],
            "additionalProperties": False,
        },
    },
    {
        "name": "search_playbook",
        "description": "Search the sales playbook for offers, limits, fees, and policies. Returns "
        "the 5 closest sections, which may not all be relevant.",
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
            "additionalProperties": False,
        },
    },
]


def search_result_blocks(query: str) -> list[dict]:
    """Playbook sections in the format Claude can cite."""
    return [
        {
            "type": "search_result",
            "source": f"playbook/{chunk['file']}",
            "title": chunk["heading"],
            "content": [{"type": "text", "text": chunk["text"]}],
            "citations": {"enabled": True},
        }
        for chunk in search_playbook(query)
    ]


def run_tool(tool: ToolUseBlock) -> dict:
    """Run one tool call and return its tool_result block."""
    result = {"type": "tool_result", "tool_use_id": tool.id}
    try:
        if tool.name == "score_customer":
            content = json.dumps(score_customer(**tool.input))
        elif tool.name == "what_if":
            content = json.dumps(what_if(**tool.input))
        elif tool.name == "search_playbook":
            content = search_result_blocks(**tool.input)
        else:
            raise ValueError(f"Unknown tool {tool.name}")
    except ValueError as error:
        # Bad input - Claude sees the message and can correct it
        return {**result, "content": str(error), "is_error": True}
    return {**result, "content": content}


def traced_tool(tool: ToolUseBlock) -> dict:
    """Run one tool call and record its input and output."""
    with TRACER.start_as_current_span(tool.name) as span:
        result = run_tool(tool)
        span.set_attributes(
            {
                "openinference.span.kind": "TOOL",
                "input.value": json.dumps(tool.input),
                "output.value": json.dumps(result["content"]),
            }
        )
    return result


# Question - one timeline that holds every step below
@TRACER.start_as_current_span("question", attributes={"openinference.span.kind": "AGENT"})
def run_agent(
    client: anthropic.Anthropic,
    messages: list[dict],
    on_tool: Callable[[str], None] = lambda name: None,
) -> Message:
    """Call Claude until it answers. Adds every step to messages."""
    for _ in range(MAX_TURNS):
        response = client.messages.create(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            system=SYSTEM_PROMPT,
            tools=TOOLS,
            messages=messages,
            output_config={"effort": "medium"},
            cache_control={"type": "ephemeral"},
        )

        # Failed stops - the reply is missing or incomplete, so don't keep it
        if response.stop_reason == "refusal":
            raise RuntimeError("Claude declined to answer this request")
        if response.stop_reason == "max_tokens":
            raise RuntimeError(f"The reply was cut off at {MAX_TOKENS} tokens")
        if response.stop_reason not in ("end_turn", "tool_use", "pause_turn"):
            raise RuntimeError(f"Unexpected stop reason: {response.stop_reason}")

        messages.append({"role": "assistant", "content": response.content})

        # Finished - this is the answer
        if response.stop_reason == "end_turn":
            return response

        # Tool calls - run them all, then send the results back together
        if response.stop_reason == "tool_use":
            results = []
            for block in response.content:
                if block.type == "tool_use":
                    on_tool(block.name)
                    results.append(traced_tool(block))
            messages.append({"role": "user", "content": results})

        # Paused - loop again so Claude can continue

    raise RuntimeError(f"No answer after {MAX_TURNS} turns")


def answer_text(response: Message) -> str:
    """The text of an answer."""
    return "".join(block.text for block in response.content if block.type == "text")


def cited_rules(response: Message) -> list[str]:
    """Headings of the playbook sections an answer cites, without repeats."""
    titles = [
        citation.title
        for block in response.content
        if block.type == "text"
        for citation in block.citations or []
    ]
    return list(dict.fromkeys(titles))
