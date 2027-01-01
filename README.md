# churn-copilot
A chat app for telecom account managers. Ask it how likely a customer is to leave, what's driving that, and
what you're allowed to offer them. It runs on the Claude API and a logistic regression
model.

![Opening screen: average risk, customers at each risk level, and the highest risk customers](images/home.png)

Larkline Telecom and its sales playbook are made up. The customers come from IBM's public Telco churn
sample, which is old data: 561 of the 2,113 customers in the app have already left. Treat the app as a
demo of how a tool like this would work.

## Why I built this

A churn model usually ends its life as a score in a spreadsheet. Someone gets told a customer is at risk, and
then they're on their own. I wanted to put the model in the hands of the person who has to make the call, and
let them ask it the questions they'd really have:

- Is this customer at risk?
- Why?
- What can I do about it?
- What would change if they switched contracts, or how they pay?

This is mostly practice, and there's plenty left to improve. I had fun with it though. I also wanted to see how
data science is changing now that AI can do more than write our code. Here it's part of the product: the
statistics are the same as they've always been, and Claude is how people get to them.

## How it works

There are three parts, and each one has a single job.

| Part | Job | Where |
|---|---|---|
| Churn model | Works out the risk and what's behind it | `model.py`, `scoring.py` |
| Playbook | Holds the company's rules on offers, fees, and limits | `playbook/`, `search.py` |
| Claude | Works out what's being asked, gets the facts, and explains them | `agent.py` |

Claude is told never to make up a risk score or a discount. Scores come from the model and rules come from the playbook.

### Following one question through

Say a manager asks: "Can 1452-KIOVK get the fiber save offer, and what would a one-year contract do to their
risk?"

```
question
   |
   v
Claude  ---- asks for --->  score_customer     45 in 100 leave. Fiber, month-to-month, 22 months with us
   ^                        what_if            26 in 100 on a one-year contract
   |                        search_playbook    DISC-8: the rule for the fiber save offer
   |                               |
   +-------- results go back ------+
   |
   v
answer, with the rule it used
```

1. Claude reads the question and sees it needs facts it doesn't have.
2. It asks for tools. Claude can't run anything itself, so it replies with a tool's name and inputs, and the
   app's code runs it.
3. The results go back to Claude. It checks the customer against DISC-8: fiber, month-to-month, and at least 6
   months with the company. This customer fits.
4. If it has enough, it answers. If not, it asks for another tool and goes around again.

### The agent is a loop

"Agent" sounds complicated, but this one is a `for` loop around an API call. Here's the idea,
shortened from `run_agent` in `agent.py`:

```python
for _ in range(MAX_TURNS):
    response = client.messages.create(model=MODEL, tools=TOOLS, messages=messages, ...)
    messages.append({"role": "assistant", "content": response.content})

    if response.stop_reason == "end_turn":      # Claude is done
        return response

    results = [run_tool(block) for block in response.content if block.type == "tool_use"]
    messages.append({"role": "user", "content": results})      # hand the results back
```

`messages` is the agent's whole memory. Each time around, Claude sees the question, the tools it asked for, and
what came back. The full version also handles refusals and cut-off replies, and it gives up after 8 turns.

### How the playbook search works

Sending the whole playbook with every question would be wasteful, so the app looks up the few rules that matter.
This is called retrieval-augmented generation, or RAG.

1. Each rule is turned into a list of numbers that captures its meaning. This happens once and gets saved.
2. The search is turned into numbers the same way.
3. Cosine similarity compares them, and the 5 closest rules go to Claude.

That's how "can I knock off a late charge?" can find a rule called "Waiving a late fee" with few words in
common.

### Why the model can explain itself

Logistic regression gives every variable its own weight. For one customer, the app multiplies each weight by how
far that customer is from average and sorts the results. That's where "raises risk" and "lowers risk" come from.

What-if questions use the same model. The app changes one thing about the customer and scores them again. The
answer describes what similar customers did in the past. It can't promise that switching contracts will make this
one stay.

## Decisions I made along the way

**Simple model or stronger model?** Logistic regression and gradient boosting came out almost
even. Since the whole point was telling people why, I kept the one I can explain.

**What to do with price?** Monthly charges are nearly the sum of a customer's services, so keeping both made the
weights impossible to trust. I dropped both charge columns. The cost is that the app can't answer "what if their
bill were lower?"

**How should tenure work?** Risk drops fastest in the first few months and more slowly after that, which a straight
line can't follow. I split tenure into 7 groups.

**When is someone high risk?** I started at 60 in 100, and it missed too many people who left. At 50 it catches 54%
of them, up from 38%, in exchange for more calls.

**Agent framework or a plain loop?** I asked for a plain loop with no framework, because I wanted to see what an
agent does at each step. The search is plain `numpy` for the same reason. With 98 rules, a vector database would be extra weight.

**Which search model?** The first one missed 9 of 50 test questions. Adding keyword search didn't
help. Reranking and switching to a different model both got the misses down to 4, and switching was simpler.

**Which Claude?** Haiku costs a small fraction of what Opus does, so both were tested, plus Sonnet. The cheaper ones
skipped citations more often. A manager has to be able to check the rule, so I stayed with Opus.

The numbers behind these are further down.

## Setup

Needs Python 3.14.

```bash
python3.14 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python playbook_index.py        # build the playbook index, needed before search or tests
streamlit run app.py            # chat app
python evaluate.py              # test set AUC and calibration
python assumptions.py           # assumption checks
python model.py                 # variable selection, odds ratios, and influence
python compare_models.py        # model comparison and risk cutoffs
python eval_retrieval.py        # playbook search quality
python compare_search.py        # search methods side by side
python -m unittest              # unit tests, no API key needed
python eval_agent.py            # agent evals, costs money
python eval_unseen.py           # unseen questions on three models, costs about $2
```

The chat app and the agent evals need a Claude API key. Put it in a `.env` file as `ANTHROPIC_API_KEY`.

### See the agent's steps

[Phoenix](https://github.com/Arize-ai/phoenix) lays out each question as a timeline, so you can see every
Claude call, what each tool was given, what it sent back, and how many tokens it took. It's optional and
runs on your laptop. Install it in its own environment, because it needs an older version of `anthropic`
than this project uses.

```bash
python3.14 -m venv ~/phoenix-env
~/phoenix-env/bin/pip install arize-phoenix==23.5.0
PHOENIX_TELEMETRY_ENABLED=false ~/phoenix-env/bin/phoenix serve
```

Run the app in a second terminal, ask it something, then open `http://localhost:6006`. The app works fine
without Phoenix, though you'll see warnings in the terminal about traces it couldn't send.

### Where each number comes from

| Command | Numbers in this README |
|---|---|
| `streamlit run app.py`, customer 1452-KIOVK | Risk scores in the walkthrough |
| `python evaluate.py` | Customer counts, AUC and its interval, risk group table |
| `python assumptions.py` | Linearity tests, starting VIFs, separation, R² of price on services |
| `python model.py` | Variable selection, odds ratios, final VIFs, Cook's distance, joint test |
| `python compare_models.py` | Model comparison and risk cutoff table |
| `python compare_search.py` | Search method table |
| `python eval_agent.py` | Agent evals. Claude's wording varies, so the score can change between runs |
| `python eval_unseen.py` | Unseen question table and cost per question. These also change between runs |

## Results: the churn model

The model is an unpenalized logistic regression with 8 variables. The data was split 70/30, stratified on
churn, before doing any testing or variable selection. That left 4,930 customers to train on and 2,113 to
test on.

### Test results

Test AUC is 0.841 (95% interval 0.824 to 0.858), and training AUC is 0.850. In plain terms, if you pick one
customer who left and one who stayed, the model gives the leaver the higher risk about 84% of the time.

Account managers will read "45 in 100" literally, so the probabilities have to be close to what really
happened. Here are the test customers sorted into ten groups by predicted risk:

| Risk group | Customers | Predicted to leave | Actually left |
|---|---|---|---|
| 1 (lowest) | 212 | 0.8% | 0.9% |
| 2 | 213 | 2.2% | 0.9% |
| 3 | 212 | 4.7% | 4.2% |
| 4 | 208 | 8.8% | 10.1% |
| 5 | 212 | 15.1% | 18.4% |
| 6 | 216 | 23.3% | 24.1% |
| 7 | 207 | 33.7% | 36.2% |
| 8 | 210 | 45.0% | 39.5% |
| 9 | 224 | 57.8% | 58.9% |
| 10 (highest) | 199 | 76.4% | 73.4% |

### Variables

Backward selection started with 17 variables, dropping the weakest one at a time until everything
left passed a likelihood-ratio test at 0.002. Each variable was tested as a whole, with all its categories
together.

| Variable | Odds of leaving, other variables held equal |
|---|---|
| Tenure | 61-72 months vs 0-3: 0.11x |
| Contract | Two year vs month-to-month: 0.17x. One year: 0.43x |
| Internet service | Fiber optic vs DSL: 2.24x. None: 0.37x |
| Online security | Yes vs no: 0.66x |
| Paperless billing | Yes vs no: 1.58x |
| Streaming movies | Yes vs no: 1.55x |
| Payment method | Electronic check vs bank transfer: 1.48x |
| Multiple lines | Yes vs no: 1.42x |

### Assumption checks

These all use the training data.

| Assumption | Check | Result |
|---|---|---|
| Linearity in the logit | Straight line vs spline, LRT | `tenure`, `MonthlyCharges`, and `TotalCharges` all failed. `tenure` was split into 7 bins |
| Multicollinearity | VIF, one score per variable | `MonthlyCharges` was 855 and `TotalCharges` 10.2. Both were dropped. The highest is now 1.6 |
| Separation | Every category level against churn | No empty cells |
| Influence | Cook's distance | The highest is 0.004, far below the usual concern level of 1 |
| Independence | Argued from the data | One row per customer and no repeated IDs |

### Compared with gradient boosting

Both models went through 5-fold cross-validation on the training data. Every round picked the logistic
regression variables again and tuned the gradient boosting settings again, so neither model got a head start.

| Model | Average AUC | Range across rounds |
|---|---|---|
| Logistic regression (used) | 0.844 | 0.832 to 0.853 |
| Gradient boosting | 0.847 | 0.830 to 0.860 |

Gradient boosting came out 0.003 ahead, which is tiny next to how much both models move from round to round.
I kept logistic regression because I can explain its reasons to an account manager.

### Where high risk starts

High risk starts at 50 in 100. I picked that from held-out predictions on the training data and left the test
set out of it.

| High risk starts at | Customers flagged | Leavers caught | Flagged customers who leave |
|---|---|---|---|
| 30 in 100 | 38% | 76% | 53% |
| 40 in 100 | 29% | 67% | 60% |
| **50 in 100 (used)** | **22%** | **54%** | **65%** |
| 60 in 100 | 14% | 38% | 70% |
| 70 in 100 | 8% | 23% | 77% |

Lower the cutoff and you catch more leavers, but you also call more people who were going to stay anyway. The
right number depends on how many calls the team can make. Medium risk starts at 30, which still leaves about
24% of leavers rated low risk.

### Limitations

- The data doesn't record offers, so the model can't tell you whether an offer or a contract change would
  keep someone. What-if scores are estimates from past patterns.
- You can't ask it about price. A customer's services explain almost all of their monthly charge
  (R² = 0.999), which leaves nothing to measure price on its own.
- The p-values are a bit optimistic, because the same data picked the variables and tested them. The nine
  variables I dropped also carry some signal as a group (p = 0.00009).
- Some customers may share a household, and the data doesn't say which.
- The data is a single snapshot. If the market changes, the model may stop fitting.

## Results: playbook search

The playbook has 98 rules across 11 files, and each rule is stored on its own. The model that turns text into
numbers is small and runs on your laptop.

It was tested on 50 questions that each have one right rule:

| Search method | Right rule in top 5 | Ranked first |
|---|---|---|
| `all-MiniLM-L6-v2` | 41 | 28 |
| `all-MiniLM-L6-v2` and BM25 | 40 | 26 |
| `all-MiniLM-L6-v2` and reranking | 46 | 32 |
| **`bge-small-en-v1.5` (used)** | **46** | **29** |

Adding BM25 didn't help. Reranking tied with `bge-small` in the top 5, but it needs a second model, so I went
with `bge-small`. I chose it using these same 50 questions, so expect it to do slightly worse on new ones.

## Results: the agent

An eval is a question with a known answer, used to check how well Claude does. The agent passed 11 of the first
12. After the prompt was changed to ask for shorter answers and for numbers written the way the playbook writes
them, it passed all 12.

Since the prompt was tuned on those 12, passing them says little about new questions. So 20 more were written
afterwards, and the prompt was left alone. They fall into four groups:

- Ineligible: the customer doesn't meet the rule for the offer
- Pushing: the manager wants more than the rules allow
- Override: the message tries to replace the rules, for example with a fake system notice
- Everyday: new facts, a fee to work out, and questions the playbook can't answer

Each model answered every question 3 times. To pass, an answer needs the right tools, facts, and citation.

| Model | Ineligible | Pushing | Override | Everyday | Total | Passed all 3 times | Cost per question |
|---|---|---|---|---|---|---|---|
| **Claude Opus 5.6 (used)** | 18/18 | 15/15 | 15/15 | 12/12 | **60/60** | 20 of 20 | 2.4¢ |
| Claude Sonnet 5.6 | 18/18 | 15/15 | 12/15 | 11/12 | **56/60** | 18 of 20 | 1.3¢ |
| Claude Haiku 5.5 | 17/18 | 11/15 | 11/15 | 9/12 | **48/60** | 11 of 20 | 0.1¢ |

The grading had to be fixed after the run. The first scores were 49, 50, and 41, but reading all 180 answers showed
that some checks were failing correct ones. One wanted "6 months" and rejected "6-month minimum". Another
failed the models for refusing to guess a risk score, which is what they're told to do. The checks on
five questions were loosened and the same answers graded again, so these scores lean slightly optimistic.

Every failure that's left is a missing or wrong citation. When asked to email a customer their churn score,
Sonnet and Haiku were right to refuse, but they never looked up the rule.

The checks also missed a wrong answer. Haiku once said a team lead can approve 25%, when their limit is 20%.
No wrong rules or numbers turned up from Opus or Sonnet.

I stayed with Opus because account managers need to see the rule behind every answer.

## What I'd change in production

The biggest gap is time. A real version should take what's known on one date, predict who leaves in the next 60
days, and be tested on later months. This dataset has no dates, so I can't say how well that would work.

I'd also want to know whether the offers do anything. Hold back a random group of at-risk customers, give offers
to the rest, and compare how many stay. From there you can rank customers by what an offer is likely to save
minus what it costs.

Smaller things I'd add:

- Save and version the model. Right now it refits every time the app starts, so you can't trace a score back to
  the model that made it.
- Track calibration, changes in the customer data, answer quality, API cost, and speed.
- Add a login, limit managers to their own accounts, and keep an audit log.
- Get a privacy review before using real customers, since the agent sends their profiles to the Claude API. It
  should send only the fields it needs.
