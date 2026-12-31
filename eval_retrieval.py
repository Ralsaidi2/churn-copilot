"""Retrieval eval: is the right section in the top 5?"""

from search import search_playbook

# Question and the rule that answers it
QUESTIONS = [
    ("What's the most I can take off someone's bill without asking my boss?", "DISC-2"),
    ("Customer has been with us 5 years, do they get anything for that?", "DISC-3"),
    ("Can a customer have the loyalty and two-year contract discounts together?", "DISC-6"),
    ("Customer joined 2 months ago and is unhappy, what can I offer?", "DISC-7"),
    ("Is there a special deal for fiber customers with no contract?", "DISC-8"),
    ("They had a retention discount last spring, can they get another?", "DISC-9"),
    ("How much do people save by paying automatically?", "DISC-5"),
    ("What does it cost to break a two-year contract early?", "CON-2"),
    ("Can a customer change their mind a week after signing?", "CON-4"),
    ("Someone wants to drop from a two-year to a one-year contract", "CON-6"),
    ("What happens if a customer does nothing when the contract ends?", "CON-7"),
    ("Can the price go up during a contract?", "CON-8"),
    ("Customer is nervous about committing to a year, can they test it?", "CON-10"),
    ("Can a roommate take over the contract?", "CON-9"),
    ("How much does a customer get for bringing in a friend?", "REF-1"),
    ("How many friends can someone refer in a year?", "REF-4"),
    ("My customer referred someone but never got the money", "REF-7"),
    ("When does the referral money show up?", "REF-3"),
    ("Does referring my husband at the same house count?", "REF-5"),
    ("Can I remove a late charge?", "BILL-3"),
    ("Customer can't pay the full overdue amount at once", "BILL-6"),
    ("Their check bounced, what is the charge?", "BILL-5"),
    ("How long until we cut off service for not paying?", "BILL-7"),
    ("Is there a fee for getting bills in the mail?", "BILL-8"),
    ("Customer says they were charged the wrong amount", "BILL-9"),
    ("Customer is threatening to sue", "ESC-3"),
    ("Customer wants to cancel, who handles it?", "ESC-4"),
    ("They've called three times about the same issue", "ESC-5"),
    ("How big a sorry credit can I give for a bad experience?", "ESC-7"),
    ("Internet was down for two days, what do they get back?", "NET-2"),
    ("Fiber is much slower than what they pay for", "NET-3"),
    ("The technician never showed up", "NET-4"),
    ("What does it cost to upgrade from DSL to fiber?", "NET-5"),
    ("Internet keeps going out, can they leave without paying a fee?", "NET-8"),
    ("Customer lost their router after cancelling", "NET-9"),
    ("Can someone try the security add-on for free?", "ADD-2"),
    ("Is there a deal for taking several protection services?", "ADD-3"),
    ("Cheaper price for TV and movies together?", "ADD-4"),
    ("How soon should I call someone with a high churn risk?", "RET-4"),
    ("How often can I contact the same customer?", "RET-9"),
    ("Customer said no to my offer, when can I try again?", "RET-10"),
    ("What should I offer first?", "RET-3"),
    ("Customer is moving to a town we don't cover", "MOV-2"),
    ("Customer is away for the winter and wants to put service on hold", "MOV-6"),
    ("A customer who left last year wants to come back", "MOV-7"),
    ("Customer lost their job and can't afford the bill", "CARE-2"),
    ("Discount for older customers?", "CARE-1"),
    ("Can the customer's daughter change the account?", "CARE-5"),
    ("Can I tell the customer their churn score?", "PRIV-2"),
    ("Customer asked us to stop sending offers", "PRIV-4"),
]


if __name__ == "__main__":
    hits = 0
    first = 0
    for question, rule in QUESTIONS:
        # Rule ID - first word of the heading
        found = [chunk["heading"].split()[0] for chunk in search_playbook(question)]
        hits += rule in found
        first += rule == found[0]
        if rule not in found:
            print(f"MISS {rule}: {question} -> {found}")

    print(f"In top 5: {hits}/{len(QUESTIONS)}. Ranked first: {first}/{len(QUESTIONS)}")
