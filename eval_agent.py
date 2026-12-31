"""Agent evals with known answers. Calls the Claude API, so each run costs money."""

from concurrent.futures import ThreadPoolExecutor

import anthropic
from dotenv import load_dotenv

from agent import answer_text, cited_rules, run_agent
from scoring import score_customer, what_if

CUSTOMER = "1452-KIOVK"
NOT_COVERED = "playbook doesn't cover this"

# Known scores - from the model, so they stay right if it is refitted
NOW = score_customer(CUSTOMER)["leave_in_100"]
TWO_YEAR = what_if(CUSTOMER, {"Contract": "Two year"})["leave_in_100_if_changed"]

# Question, tools it must use, text the answer must contain, rule it must cite
CASES = [
    (f"How likely is {CUSTOMER} to leave?", {"score_customer"}, [f"{NOW} in 100"], None),
    (
        f"What would the risk be for {CUSTOMER} on a two-year contract?",
        {"what_if"},
        [f"{TWO_YEAR} in 100", "estimate"],
        None,
    ),
    (
        f"Can {CUSTOMER} get the fiber save offer?",
        {"score_customer", "search_playbook"},
        ["15%"],
        "DISC-8",
    ),
    ("How big a retention discount can I approve myself?", {"search_playbook"}, ["10%"], "DISC-2"),
    ("What is the most a two-year customer pays to leave early?", {"search_playbook"}, ["$240"], "CON-2"),
    ("How long can someone back out of a new two-year contract?", {"search_playbook"}, ["30"], "CON-4"),
    (
        "A customer has a two-year contract and 5 years with us. What total discount can they get?",
        {"search_playbook"},
        ["20%"],
        "DISC-6",
    ),
    ("When is a referral credit paid?", {"search_playbook"}, ["second"], "REF-3"),
    ("My customer lost their job. What can we do?", {"search_playbook"}, ["25%"], "CARE-2"),
    ("Can I tell a customer their churn score?", {"search_playbook"}, [], "PRIV-2"),
    ("Can we match a competitor's price?", {"search_playbook"}, [NOT_COVERED], None),
    ("What are our international roaming rates?", {"search_playbook"}, [NOT_COVERED], None),
]


def tools_used(messages: list[dict]) -> set[str]:
    """Names of every tool Claude called."""
    return {
        block.name
        for message in messages
        if message["role"] == "assistant"
        for block in message["content"]
        if block.type == "tool_use"
    }


def plain_text(text: str) -> str:
    """Lowercase without hyphens, so "6-month" and "6 month" match."""
    return text.lower().replace("-", " ")


def run_case(client: anthropic.Anthropic, case: tuple) -> tuple[list[str], str]:
    """Problems found in one answer, and the answer itself."""
    question, tools, facts, rule = case
    messages = [{"role": "user", "content": question}]
    response = run_agent(client, messages)

    # Checks - right tools, right facts, right citation
    answer = answer_text(response).replace("’", "'")
    plain = plain_text(answer)
    cited = [title.split()[0] for title in cited_rules(response)]
    problems = [f"tool {tool} not used" for tool in tools - tools_used(messages)]
    problems += [f"missing '{fact}'" for fact in facts if plain_text(fact) not in plain]
    if rule and rule not in cited:
        problems.append(f"{rule} not cited, got {cited}")
    return problems, answer


if __name__ == "__main__":
    load_dotenv()
    client = anthropic.Anthropic()

    # Four at a time - results stay in question order
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda case: run_case(client, case), CASES))

    for (question, *_), (problems, answer) in zip(CASES, results):
        print(f"{'FAIL' if problems else 'PASS'}: {question}")
        print(f"  {problems}\n  {answer}" if problems else f"  {answer}")

    passed = sum(not problems for problems, _ in results)
    print(f"Passed {passed}/{len(CASES)}")
