# churn-copilot
AI agent that helps telecom account managers spot customers likely to churn, understand why, and find retention offers in the sales playbook. Built with the Claude API and logistic regression.

The company and its sales playbook are fictional. The customer data is IBM's public Telco churn
sample dataset.

## Status

The churn model, playbook search, agent, and chat app are built. The agent passed
11 of 12 evals on its first run with the real Claude API, and 12 of 12 after two prompt changes: shorter
answers, and numbers written as the playbook writes them.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install pandas scikit-learn scipy sentence-transformers anthropic python-dotenv streamlit
python playbook_index.py        # build the playbook index, needed before search or tests
streamlit run app.py            # chat app
python evaluate.py              # test set AUC and calibration
python assumptions.py           # assumption checks
python model.py                 # odds ratios and influence
python eval_retrieval.py        # playbook search quality
python -m unittest              # unit tests, no API key needed
python eval_agent.py            # agent evals, costs money
```

The chat app and agent evals read `ANTHROPIC_API_KEY` from a `.env` file.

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
| `all-MiniLM-L6-v2` and BM25 | 40 | 25 |
| `all-MiniLM-L6-v2` and reranking | 46 | 32 |
| **`bge-small-en-v1.5` (used)** | **46** | **29** |

BM25 did not help. Reranking matched `bge-small` in the top 5 but needs a second model. The method
was chosen on these same 50 questions, so its score is slightly optimistic.
