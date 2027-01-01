"""Retention Copilot chat app."""

import json
import logging
import os

import anthropic
import streamlit as st
from anthropic.types import Message
from dotenv import load_dotenv
from phoenix.otel import register

from agent import answer_text, cited_rules, run_agent
from scoring import (
    CUSTOMERS,
    HISTORICAL_NOTE,
    risk_level,
    score_customer,
    score_everyone,
)
from search import CHUNKS

RULE_TEXT = {chunk["heading"]: chunk["text"] for chunk in CHUNKS}

FACTOR_NAMES = {
    "tenure_group": "Months with us",
    "InternetService": "Internet",
    "Contract": "Contract",
    "PaperlessBilling": "Paperless billing",
    "StreamingMovies": "Streaming movies",
    "OnlineSecurity": "Online security",
    "PaymentMethod": "Pays by",
    "MultipleLines": "Multiple lines",
}

TOOL_MESSAGES = {
    "score_customer": "Checking risk...",
    "what_if": "Trying the change...",
    "search_playbook": "Searching the playbook...",
}

CUSTOMER_QUESTIONS = [
    "What can I offer them?",
    "What if they sign for two years?",
    "Can they get 20% off?",
]
PLAYBOOK_QUESTIONS = [
    "How big a discount can I approve?",
    "What does it cost to leave a contract early?",
    "How do referrals work?",
]


@st.cache_resource
def start_tracing() -> None:
    """Send every Claude call to Phoenix. Runs once, not on every click."""
    register(
        project_name="churn-copilot",
        endpoint="http://localhost:6006/v1/traces",
        auto_instrument=True,
        batch=True,
    )


def plain(text: str) -> str:
    """Text with dollar signs escaped, so Streamlit doesn't read them as math."""
    return text.replace("$", "\\$")


def start_new_chat() -> None:
    """Clear the conversation."""
    st.session_state.messages = []
    st.session_state.turns = []


def open_customer(customer_id: str) -> None:
    """Select a customer and start a new chat."""
    st.session_state.customer_id = customer_id
    start_new_chat()


def show_level_card(level: str, text: str) -> None:
    """Card in the color of a risk level."""
    card = {"High": st.error, "Medium": st.warning, "Low": st.success}[level]
    card(text)


def show_overview() -> None:
    """Average risk, customers at each level, and who to call first."""
    scores = score_everyone()

    # Cards - average, then the count at each level
    st.markdown("#### Your customers at a glance")
    st.caption(HISTORICAL_NOTE)
    average, *levels = st.columns(4)
    average.info(f"### {scores['leave_in_100'].mean():.0f} in 100\nAverage risk")
    for column, level in zip(levels, ["High", "Medium", "Low"]):
        with column:
            show_level_card(level, f"### {(scores['level'] == level).sum():,}\n{level} risk")

    # Call list - the five at highest risk
    st.markdown("#### Highest risk customers")
    with st.container(border=True, gap="xxsmall"):
        for customer in scores.head(5).itertuples():
            name, risk, tenure, bill = st.columns([3, 2, 2, 2], vertical_alignment="center")
            name.button(
                customer.Index, type="primary", on_click=open_customer, args=[customer.Index]
            )
            risk.markdown(f":red[**{customer.leave_in_100} in 100**]")
            tenure.markdown(f"{customer.tenure} month{'' if customer.tenure == 1 else 's'}")
            bill.markdown(plain(f"${customer.MonthlyCharges:.2f} a month"))


def show_customer(customer_id: str) -> None:
    """Risk, main drivers, and basic facts for the selected customer."""
    score = score_customer(customer_id)
    leavers = score["leave_in_100"]
    level = risk_level(leavers)
    show_level_card(level, f"**{level} risk**\n## {leavers} in 100\nsimilar customers leave")

    # Drivers - the five strongest, grouped by direction
    drivers = score["drivers"][:5]
    for effect, title, arrow in [
        ("raises risk", "Raises risk", ":red[▲]"),
        ("lowers risk", "Lowers risk", ":green[▼]"),
    ]:
        group = [driver for driver in drivers if driver["effect"] == effect]
        if group:
            lines = [f"{arrow} {FACTOR_NAMES[d['factor']]}: {d['value']}" for d in group]
            st.markdown("  \n".join([f"**{title}**", *lines]))

    profile = score["profile"]
    st.caption(
        plain(f"{profile['tenure']} months with us · ${profile['MonthlyCharges']:.2f} a month")
    )


def what_if_results(messages: list[dict]) -> list[dict]:
    """Successful what-if results in a list of messages."""
    # Tool names - results only carry the ID of the call they answer
    blocks = [block for m in messages if m["role"] == "assistant" for block in m["content"]]
    calls = {block.id for block in blocks if block.type == "tool_use" and block.name == "what_if"}

    return [
        json.loads(result["content"])
        for m in messages
        if m["role"] == "user" and isinstance(m["content"], list)
        for result in m["content"]
        if result["tool_use_id"] in calls and "is_error" not in result
    ]


def show_what_if(result: dict) -> None:
    """Before and after card for a what-if score."""
    with st.container(border=True):
        changes = ", ".join(
            f"{FACTOR_NAMES[factor]}: {value}" for factor, value in result["changes"].items()
        )
        st.markdown(f":violet-badge[Model estimate] {changes}")
        now, changed = st.columns(2)
        now.metric("Now", f"{result['leave_in_100_now']} in 100")
        changed.metric("With this change", f"{result['leave_in_100_if_changed']} in 100")


def show_turn(question: str, response: Message, what_ifs: list[dict]) -> None:
    """One question and its answer."""
    with st.chat_message("user", avatar="👤"):
        st.markdown(plain(question))

    with st.chat_message("assistant", avatar=":material/support_agent:"):
        for result in what_ifs:
            show_what_if(result)
        st.markdown(plain(answer_text(response)))

        # Rules - each opens the exact playbook text
        with st.container(horizontal=True):
            for heading in cited_rules(response):
                with st.popover(heading.split()[0], type="primary", width=130):
                    st.markdown(plain(f"**{heading}**\n\n{RULE_TEXT[heading]}"))


def ask(question: str, customer_id: str | None) -> None:
    """Send a question to the agent and save the answer."""
    if "ANTHROPIC_API_KEY" not in os.environ:
        raise RuntimeError("ANTHROPIC_API_KEY is missing. Add it to the .env file")

    # Selected customer - told to Claude with the question
    content = f"Selected customer: {customer_id}\n\n{question}" if customer_id else question

    # Working copy - a failed question leaves the saved chat unchanged
    messages = [*st.session_state.messages, {"role": "user", "content": content}]
    start = len(messages)
    with st.status("Thinking...") as status:
        response = run_agent(
            anthropic.Anthropic(),
            messages,
            on_tool=lambda name: status.update(label=TOOL_MESSAGES[name]),
        )

    st.session_state.messages = messages
    st.session_state.turns.append((question, response, what_if_results(messages[start:])))


def copilot_page() -> None:
    """Customer panel and chat."""
    # Left panel - customer picker and risk
    with st.sidebar:
        st.title(":blue[Retention Copilot]")
        customer_id = st.selectbox(
            "Customer",
            CUSTOMERS.index,
            index=None,
            placeholder="Pick or search an ID",
            key="customer_id",
            on_change=start_new_chat,
        )
        if customer_id:
            show_customer(customer_id)
        st.caption("Larkline Telecom and its playbook are fictional. Customers are historical.")

    # Chat - earlier turns, then suggestions if it is empty
    for turn in st.session_state.turns:
        show_turn(*turn)

    question = st.chat_input("Ask about this customer or the playbook")
    if not st.session_state.turns:
        if customer_id:
            st.header("How can I help?")
        else:
            show_overview()
        with st.container(horizontal=True):
            for suggestion in CUSTOMER_QUESTIONS if customer_id else PLAYBOOK_QUESTIONS:
                if st.button(suggestion, type="primary"):
                    question = suggestion

    if question:
        with st.chat_message("user", avatar="👤"):
            st.markdown(plain(question))
        try:
            ask(question, customer_id)
        except (RuntimeError, anthropic.APIError):
            # Failure - simple message on screen, full error in the terminal
            logging.exception("Question failed")
            st.error("Something went wrong. Please try again.")
        else:
            st.rerun()


load_dotenv()

# Tracing - only when asked for
if os.environ.get("PHOENIX_ENABLED") == "true":
    start_tracing()

st.set_page_config(page_title="Retention Copilot", page_icon=":material/support_agent:")
if "turns" not in st.session_state:
    start_new_chat()

# Selected customer - kept while another page is open
if "customer_id" in st.session_state:
    st.session_state.customer_id = st.session_state.customer_id

# Pages - links at the top of the left panel
pages = [
    st.Page(copilot_page, title="Copilot", icon=":material/support_agent:"),
    st.Page("customer_data.py", title="Customer data", icon=":material/table:"),
]
st.navigation(pages).run()
