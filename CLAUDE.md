# Retention Copilot

A chat app for telecom account managers. They can ask how likely a customer is to churn, what is
driving it, and what they can offer. They can also ask any sales playbook question, with or
without naming a customer.

This is a portfolio project. The main goal is for me to understand agent architecture, so clear
code matters more than extra features.

## How to work with me

- Work in small steps. Propose a short plan, then build one piece at a time.
- After each piece, explain how it works and why, with a short example.
- Ask before adding a dependency, a framework, or a feature I didn't request.
- I design the model. Show me test results and options, and let me make the modeling decisions.
- Commit only when I ask.

## Architecture rules

- **The model scores, the playbook sets the rules, and Claude connects them.**
- Every probability comes from a tool that runs the model. Claude never estimates one.
- Every offer, limit, or policy comes from the playbook and cites the rule it used.
- If the playbook doesn't cover a question, the app says so. It never guesses.
- Write the agent loop by hand with the `anthropic` SDK. No agent frameworks.
- Handle every stop reason, cap the number of turns, and send tool errors back to Claude.
- Tools are read-only.
- The playbook and company are fictional. Label them that way in the app and README.

## RAG rules

RAG is for the playbook only. Customer data is a table, so it goes through the model tools.

- **Documents:** write a fictional playbook of about 30 pages across several markdown files, such
  as discounts, referrals, contracts, billing, and escalation. It must be too long to paste into
  every prompt. Include similar rules and exceptions so retrieval has to work.
- **Chunking:** one chunk per section, split at headings. Keep the file name and heading with each
  chunk so it can be cited.
- **Embeddings:** use a small local `sentence-transformers` model, so no second API key is needed.
- **Index:** build it with its own script and save it to disk. Raise an error if it is missing.
- **Search:** cosine similarity in `numpy`, written by hand. No vector database or RAG framework.
- **Agent tool:** `search_playbook(query)` returns the top 5 chunks as `search_result` blocks with
  citations enabled. Claude writes the query and can search again if the results don't answer it.
- **Answers:** use only retrieved text, and cite it. If nothing relevant comes back, say so.
- **Improvements:** measure retrieval first. Add keyword search (BM25) or reranking only if the
  evals show misses, and show me the before and after.

## Modeling rules

- Data: the IBM Telco customer churn dataset.
- Use unpenalized logistic regression in scikit-learn: `LogisticRegression(alpha=0)`. The default
  penalizes coefficients, so always set `alpha`.
- Split 70/30, stratified on churn, before any testing or selection. Never fit, bin, or select
  using test data.
- Select variables with likelihood-ratio tests at alpha = 0.002. Test whole variables, not
  individual dummy levels.
- Check and report every assumption:
  - Linearity in the logit: compare a straight line with a spline using an LRT. If it fails, bin.
  - Multicollinearity: VIF.
  - Separation: cross-tab every category level against churn. Merge levels with a zero cell.
  - Influence: Cook's distance.
  - Independence: argue it from how the data was collected.
- Report test AUC and calibration, because managers will take the probabilities literally.

Known issues to expect:
- `TotalCharges` is blank for the 11 customers with zero tenure, and is roughly tenure times
  monthly charges.
- `tenure` and `MonthlyCharges` have both failed the linearity check.
- `MonthlyCharges` is nearly the sum of a customer's services, so its VIF is extreme.
- The data doesn't record offers. Never claim that an offer lowers churn. Label what-if scores
  as model estimates.

## Interface rules

- Users are busy, non-technical account managers on a laptop.
- Keep it colorful, rounded, and light on text. The accent is IBM blue, `#0F62FE`.
- Red, orange, and green only show risk. Violet only shows model estimates.
- Say "87 in 100 similar customers leave". Don't show AUC, K-S, p-values, or log-odds in the app.
- Model results and assumption checks belong in the README.

## Code rules

- Simple beats complex. Have one way to do each thing.
- No fallbacks or backup paths. Raise a clear error when something is missing or wrong.
- Give each function one responsibility.
- Fix root causes, not symptoms. Keep changes small and focused.
- Comment each step as `# Label - logic in words`, such as `# Test - everyone not in train`. Keep
  the why in chat.

## Testing

- Unit tests run without an API key, using a fake client in place of Claude.
- Evals are questions with known answers that check the tool used, the facts, and the citation.
  Include questions the playbook can't answer.
- Test retrieval separately from answers: for each playbook question, is the right section in the
  top 5? This shows whether a wrong answer came from the search or from Claude.
- Rerun the evals after changing the prompt, tools, model, or chunking. They cost money, so ask first.

## Secrets

- The API key lives in `.env` as `ANTHROPIC_API_KEY`. Never print, log, or commit it.
- Check that `.env` is in `.gitignore` before the first commit.

## Commands

Add the setup, run, test, and eval commands here as they are created.

- Create the environment (Python 3.14): `python3.14 -m venv .venv`
- Activate it before every command below: `source .venv/bin/activate`
- Setup: `pip install -r requirements.txt`
- Run the app: `streamlit run app.py`
- Build the playbook index: `python playbook_index.py`
- Assumption checks: `python assumptions.py`
- Variable selection and final model: `python model.py`
- Test set results: `python evaluate.py`
- Unit tests: `python -m unittest`
- Retrieval eval: `python eval_retrieval.py`
- Model comparison and risk cutoffs: `python compare_models.py`
- Search comparison: `python compare_search.py`
- Agent evals (paid, ask first): `python eval_agent.py`
- Unseen agent evals on three models (about $2, ask first): `python eval_unseen.py`. Never tune the
  prompt on these questions.
