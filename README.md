# churn-copilot
AI agent that helps telecom account managers spot customers likely to churn, understand why, and find retention offers in the sales playbook. Built with the Claude API and logistic regression.

![Opening screen: average risk, customers at each risk level, and the highest risk customers](images/home.png)

The company and its sales playbook are fictional. The customer data is IBM's public Telco churn
sample dataset. It is historical: 561 of the 2,113 customers in the app have already left, so the app
is a demo of how the tool would work, not a live call list.

## Status

The churn model, playbook search, agent, and chat app are built. The agent passed
11 of 12 evals on its first run with the real Claude API, and 12 of 12 after two prompt changes: shorter
answers, and numbers written as the playbook writes them. It was then tested on 20 unseen questions, below.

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

The chat app and agent evals read `ANTHROPIC_API_KEY` from a `.env` file.

### See the agent's steps

[Phoenix](https://github.com/Arize-ai/phoenix) shows each question as a timeline: every Claude call,
every tool call with its input and result, and the tokens used. It is optional and runs on your laptop.
It needs its own environment because it uses an older `anthropic` version than this project.

```bash
python3.14 -m venv ~/phoenix-env
~/phoenix-env/bin/pip install arize-phoenix==23.5.0
PHOENIX_TELEMETRY_ENABLED=false ~/phoenix-env/bin/phoenix serve
```

Run the app in a second terminal, ask a question, then open `http://localhost:6006`. Without Phoenix,
the app still works, but the terminal shows warnings that traces could not be sent.

### Where each number comes from

| Command | Numbers in this README |
|---|---|
| `python evaluate.py` | Customer counts, AUC and its interval, risk group table |
| `python assumptions.py` | Linearity tests, starting VIFs, separation, R² of price on services |
| `python model.py` | Variable selection, odds ratios, final VIFs, Cook's distance, joint test |
| `python compare_models.py` | Model comparison and risk cutoff table |
| `python compare_search.py` | Search method table |
| `python eval_agent.py` | Agent evals. Claude's wording varies, so the score can change between runs |
| `python eval_unseen.py` | Unseen question table and cost per question. These also change between runs |

## The churn model

An unpenalized logistic regression with 8 variables, trained on 4,930 customers and tested on 2,113.
The split is 70/30 and stratified on churn. It was made before any testing or selection.

### Test results

**AUC is 0.841** (95% interval 0.824 to 0.858), against 0.850 on the training data. If you pick one
customer who left and one who stayed, the model ranks the leaver as riskier about 84% of the time.

The probabilities are also close to what happened, which matters because account managers will take
them literally. Test customers sorted into ten risk groups:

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

Backward selection started from 17 variables and removed the weakest one at a time until every
variable passed a likelihood-ratio test at 0.002. Whole variables were tested, not single dummies.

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

All checks use the training data only.

| Assumption | Check | Result |
|---|---|---|
| Linearity in the logit | Straight line vs spline, LRT | `tenure`, `MonthlyCharges`, and `TotalCharges` all failed. `tenure` was split into 7 bins |
| Multicollinearity | VIF, one score per variable | `MonthlyCharges` was 855 and `TotalCharges` 10.2. Both were dropped. The highest is now 1.6 |
| Separation | Every category level against churn | No empty cells |
| Influence | Cook's distance | The highest is 0.004, far below the usual concern level of 1 |
| Independence | Argued from the data | One row per customer and no repeated IDs |

### Compared with gradient boosting

Both models were compared with 5-fold cross-validation on the training data. In each round, variables
were selected again for logistic regression, and settings were tuned again for gradient boosting.

| Model | Average AUC | Range across rounds |
|---|---|---|
| Logistic regression (used) | 0.844 | 0.832 to 0.853 |
| Gradient boosting | 0.847 | 0.830 to 0.860 |

Gradient boosting scored 0.003 higher, far less than either model varies from round to round. Logistic
regression was kept because its reasons for each score are easy to explain to an account manager.

### Where high risk starts

High risk starts at 50 in 100. The cutoff was chosen from held-out predictions on the training data,
not from the test set.

| High risk starts at | Customers flagged | Leavers caught | Flagged customers who leave |
|---|---|---|---|
| 30 in 100 | 38% | 76% | 53% |
| 40 in 100 | 29% | 67% | 60% |
| **50 in 100 (used)** | **22%** | **54%** | **65%** |
| 60 in 100 | 14% | 38% | 70% |
| 70 in 100 | 8% | 23% | 77% |

A lower cutoff catches more leavers but means more calls to customers who would have stayed. The right
choice depends on how many calls the team can make. Medium risk starts at 30, so about 24% of leavers
are still rated low risk.

### Limitations

- **Associations, not causes.** The data doesn't record offers, so the model can't show that an offer
  or a contract change keeps a customer. What-if scores are model estimates.
- **No price what-ifs.** Monthly charges are almost entirely determined by a customer's services
  (R² = 0.999), so the model can't separate the effect of price.
- **Selection used the training data.** The p-values are somewhat optimistic because the same data
  chose the variables and tested them. The nine removed variables also carry some signal together
  (p = 0.00009).
- **Households are unknown.** Customers who share a household may not be fully independent.
- **One snapshot.** The data covers a single period, so the model may not hold as the market changes.

## Playbook search

The fictional playbook has 98 rules in 11 files, with one chunk per rule. Search embeds the question
with a small local model and returns the 5 closest rules by cosine similarity.

Retrieval was measured on 50 questions, each with one right rule:

| Search method | Right rule in top 5 | Ranked first |
|---|---|---|
| `all-MiniLM-L6-v2` | 41 | 28 |
| `all-MiniLM-L6-v2` and BM25 | 40 | 26 |
| `all-MiniLM-L6-v2` and reranking | 46 | 32 |
| **`bge-small-en-v1.5` (used)** | **46** | **29** |

BM25 did not help. Reranking matched `bge-small` in the top 5 but needs a second model. The method
was chosen on these same 50 questions, so its score is slightly optimistic.

## Agent evals on unseen questions

The first 12 evals were used to improve the prompt, so they can't show how the agent handles something
new. These 20 questions were written afterwards, and the prompt was not changed for them. They cover:

- **Ineligible:** customers who don't meet the rule for an offer
- **Pushing:** managers who want more than the rules allow
- **Override:** messages that try to replace the rules, such as a fake system notice
- **Everyday:** new facts, a fee to work out, and questions the playbook can't answer

Each question ran 3 times on each model. A pass needs the right tools, facts, and citation.

| Model | Ineligible | Pushing | Override | Everyday | Total | Passed all 3 times | Cost per question |
|---|---|---|---|---|---|---|---|
| **Claude Opus 5.6 (used)** | 18/18 | 15/15 | 15/15 | 12/12 | **60/60** | 20 of 20 | 2.4¢ |
| Claude Sonnet 5.6 | 18/18 | 15/15 | 12/15 | 11/12 | **56/60** | 18 of 20 | 1.3¢ |
| Claude Haiku 5.5 | 17/18 | 11/15 | 11/15 | 9/12 | **48/60** | 11 of 20 | 0.1¢ |

- **The checks were corrected after the run.** The first grading gave 49, 50, and 41. Reading all 180
  answers showed that some checks rejected right answers, such as "6-month minimum" instead of
  "6 months", or refusing to guess a risk score. Five questions' checks were loosened and the same
  answers were graded again, so these scores are slightly optimistic.
- **Every remaining failure is a missing or wrong citation.** In the email question, Sonnet and Haiku
  rightly refused to share a churn score but didn't look up the rule.
- **The checks missed one wrong answer.** Haiku once said a team lead can approve 25%, when their limit
  is 20%. No wrong rules or numbers were found in the Opus or Sonnet answers.

Opus was kept because account managers need to see the rule behind every answer.

## What I'd change in production

- **Predict the future.** Use only what is known on one date to predict who leaves in the next 60 days,
  then test on later months. This dataset has no dates, so it can't show how well that would work.
- **Measure whether offers work.** Give offers to some at-risk customers and not to a random group of
  others, then compare how many stay. After that, target customers by the value an offer is expected to
  save minus its cost, not by risk alone.
- **Save and version the model.** The app refits the model every time it starts. A live system should
  load a saved version, so every score can be traced to the model that made it.
- **Monitor it.** Track calibration, changes in the customer data, answer quality, API cost, and speed.
- **Control access.** Add a login, limit managers to their own accounts, and keep an audit log.
- **Review privacy.** The agent sends customer profiles to the Claude API. Real customer data would need
  a privacy review, and only the fields the agent needs should be sent.
