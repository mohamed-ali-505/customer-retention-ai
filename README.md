# Customer retention for an online store

Predicts which customers will buy again in the next 90 days, estimates how much they will spend, and prepares a weekly contact list with a short written summary for the sales team.

Built on real transactions from a UK online gift store (UCI Online Retail II, December 2009 to December 2011).

In short: on a final test the model had not seen, contacting the top 20% of customers would have reached 72.6% of the real revenue of the next 90 days, against 59.7% for a simple "bought recently" rule. A simple ranking by last year's spend did equally well (72.7%). The model's added value is the purchase probability and the reasons for each customer.

![Priority list with the weekly summary](docs/screenshots/priority.png)

![Overview page](docs/screenshots/overview.png)

## Main results

All results are for the final test: 5,248 customers, scored as of 10 September 2011 and compared with what they really bought in the next 90 days. The model was chosen and saved before this test was run.

**Who will buy again**

| | ROC-AUC | PR-AUC | Precision | Recall | Brier (lower is better) |
|---|---|---|---|---|---|
| Recency rule | 0.762 | 0.685 | 0.751 | 0.289 | 0.216 |
| Logistic Regression (chosen) | 0.805 | 0.782 | 0.832 | 0.440 | 0.189 |

**Share of real revenue that came from the top 20% of customers**

| Ranking | Share of revenue |
|---|---|
| Random choice | 20.0% |
| Recency rule | 59.7% |
| Model: expected spend | 72.6% |
| Past-year spend, no model | 72.7% |
| Best possible | 86.8% |

![Revenue coverage](reports/figures/revenue_coverage.png)

**What this means**

- The model is clearly better than the recency rule. The ROC-AUC gain is 0.035 to 0.050 and the revenue gain is 7 to 18 percentage points (95% intervals).
- **Ranking by last year's spend covers 72.7% of revenue, about the same as the model's 72.6%.** The difference is between -0.9 and +0.5 points, so it is noise. If the only goal is a list of the biggest future buyers, no model is needed.
- **The model adds the purchase probability and the reasons.** That is what separates a valuable customer who will probably come back anyway from one who may not.
- **The model underestimates autumn.** It predicted that 32.6% of customers would buy and 43.5% did. Its total expected spend was 58% of the real total. Use it to rank customers, not to forecast sales. See [Limitations](#limitations).

## How it works

```mermaid
flowchart LR
    A[UCI Excel file] --> B[Cleaning rules<br>with a log]
    B --> C[(SQLite)]
    C --> D[SQL queries<br>and notebook]
    C --> E[Features known<br>before the cutoff]
    E --> F[Chance of buying]
    E --> G[Spend if they buy]
    F --> H[Priority list<br>and reasons]
    G --> H
    H --> I[Streamlit app]
    H --> J[FastAPI]
    J --> K[Summary: Gemini or Groq<br>number check, else template]
    K --> L[n8n every Monday]
    L --> M[CSV and summary<br>to a mock CRM]
```

### 1. Cleaning

| Rule | Rows removed | Why |
|---|---|---|
| Exact duplicates | 34,335 | Most come from 1-9 December 2010, which is in both yearly sheets |
| Missing customer ID | 235,151 | Cannot be linked to a customer |
| Non-product codes | 3,660 | Postage, fees, manual adjustments, vouchers, tests |
| Zero or negative price | 60 | Not sales |
| Cancellations and returns | 17,586 | Moved to their own table |

1,067,371 raw rows become 776,579 sale lines from 5,852 customers.

- **Cancelled orders.** 6,029 sale lines worth GBP 582,490 were later cancelled in full. They stay in the data with the date of the cancellation. A model that scores customers in June must not know about a cancellation made in July.
- **Partial returns** are kept in the returns table but not subtracted from customer spend.
- **December 2011** stops on the 9th, so it is left out of monthly trends.

### 2. Analysis

[The notebook](notebooks/analysis.ipynb) covers revenue, repeat purchase, cohort retention and RFM segments. The queries are in [sql/](sql).

- 27.6% of customers ordered only once. The 16.4% with 10 or more orders bring 67.8% of revenue.
- 80.5% of repeat orders come within 90 days of the previous one. This is why the prediction window is 90 days.
- On average 20.6% of new customers are active in the month after their first purchase.

### 3. Prediction without seeing the future

| Use | Cutoff dates | Outcome window |
|---|---|---|
| Training | 17 Jun 2010, 15 Sep 2010, 14 Dec 2010, 14 Mar 2011 | 90 days after each |
| Choosing the model | 12 Jun 2011 | 90 days |
| Final test | 10 Sep 2011 | 90 days, ends 9 Dec 2011 |

No window overlaps a later cutoff. [A test](tests/test_leakage.py) changes everything after a cutoff and checks that the features stay exactly the same.

Results on the validation cutoff:

| | ROC-AUC | PR-AUC | Precision | Recall | Brier |
|---|---|---|---|---|---|
| Recency rule | 0.776 | 0.580 | 0.640 | 0.373 | 0.181 |
| Logistic Regression | 0.815 | 0.722 | 0.720 | 0.535 | 0.154 |
| Random Forest | 0.817 | 0.728 | 0.731 | 0.518 | 0.152 |
| Gradient Boosting | 0.814 | 0.721 | 0.741 | 0.495 | 0.154 |

The three models are almost equal. The rule was fixed in code: take the simplest one within 0.01 PR-AUC of the best. That is Logistic Regression.

### 4. Value

Expected spend = chance of buying x spend if they buy.

| Final test, GBP | Average error | Average error without the top 1% of buyers | RMSE | Predicted total / real total |
|---|---|---|---|---|
| Model | 394 | 276 | 2,429 | 0.58 |
| Average of all customers | 643 | 457 | 3,175 | 0.78 |
| Customer's own past average | 411 | 314 | 1,878 | 0.91 |

Very large buyers decide the result: the top 1% made 37.0% of the revenue in this window. The model has the lowest average error, but it is worse than the customer's own average on RMSE and on the total, because it underestimates the largest buyers. Capping large buyers during training was tried and made the validation error worse, so it is not used.

### 5. Priority list

1. **Value decides who is on the list:** the top 20% by expected spend.
2. **Risk decides who is called first:** the chance of not buying x spend if they buy.

Risk is not used to choose the group. On the validation cutoff, a top 20% chosen by risk x spend covered only 27.3% of revenue, against 78.7% for expected spend.

### 6. Reasons

For each customer the app answers: "if this customer were typical in this one aspect, how would the chance change?" Features that depend on each other move together, because an impossible customer gives a misleading reason.

![Customer lookup page with the reasons](docs/screenshots/customer.png)

### 7. Weekly summary

Python calculates every number. The language model only writes sentences.

- It receives [totals and segment numbers](reports/example_summary.json), never customer rows or IDs.
- Every number in its text must exist in the input, with the same unit: 50 customers is not 50%. If one does not, the text is rejected and a fixed template is used.
- The result is saved, so repeating a week does not call the model again.

Two free providers sit behind one function, [`generate()`](retention/llm.py):

| | Model | Free tier on 22 December 2026 |
|---|---|---|
| Primary | `gemini-helium` | Free of charge; limits are shown per project in AI Studio |
| Fallback | `openai/gpt-oss-120b` on Groq | 10 requests a minute, 100 a day |

- Rate limit, timeout or outage: one retry, then the other provider.
- Wrong key or bad request: no switch, a clear error, and the template for that week.
- No key, or both providers down: the template.
- Logs contain the provider, model, time and reason for switching. They never contain keys or text.
- `generate(..., only="groq")` turns switching off, for evaluations that must use one model.

Keep billing off in both accounts. The code cannot check that.

### 8. Weekly automation

[The n8n workflow](n8n/weekly_contact_list.json) runs every Monday: prepare the week, create the CSV, send it with the summary to a mock CRM endpoint, mark the week as sent.

A week is claimed in a database before it is sent, and only the first claim succeeds. If a run crashes halfway, that week is not sent again until a person checks it: a missed list is better than a double one. The data is static, so the default date is always the newest one in the data. Pass `as_of` to `/weekly-run` to replay other weeks.

## Run it

Needs Python 3.12 to 3.14 and about 160 MB for the data.

```bash
./setup.sh
```

This installs the packages, downloads the data from UCI, trains, runs the final test and prepares a weekly list. Then:

```bash
.venv/bin/streamlit run app/streamlit_app.py
```

```bash
.venv/bin/uvicorn api.main:app
```

```bash
.venv/bin/pytest
```

To use a language model, add one or both keys to `.env` and check them with `.venv/bin/python -m retention.llm`. Everything works without them.

With Docker, after `./setup.sh` (app on port 8501, API docs on port 8000 at `/docs`, n8n on port 5678):

```bash
docker compose up --build -d
```

```bash
docker compose exec n8n n8n import:workflow --input=/workflows/weekly_contact_list.json
```

The tests and GitHub Actions use a small fake dataset, with no download and no key.

## Limitations

- **Likely to buy is not the same as worth calling.** The data has no record of who was contacted. The model shows who is likely to buy, not whether a call causes a purchase. Some customers on the list would buy anyway.
  - *How an A/B test would answer it:* take the weekly list, randomly give half of the customers a call and leave the other half alone, then compare purchases and spend after 90 days. The difference is the real effect of the call. Decide the sample size and the main metric before starting.
- **The chances are too low in autumn.** On the final test the model predicted 32.6% on average and 43.5% really bought. The test window is the busy season, and only one earlier autumn was available for training. The ranking still works, but the percentages and totals should not be used as a forecast.

  ![Calibration](reports/figures/calibration.png)
- One store and two years of data. Many customers are wholesalers, so the results may not carry over to a normal consumer shop.
- Rows without a customer ID are removed, so revenue here is lower than the store's real revenue.
- The number check proves that a number exists in the data. It does not prove that the sentence around it is right.
- The API has no login. It is meant for one computer and only listens there.

## Project layout

| Path | Content |
|---|---|
| `retention/` | All logic: cleaning, features, models, priority, reasons, summary, weekly run |
| `sql/` | Business queries |
| `notebooks/` | Analysis |
| `app/`, `api/` | Streamlit app and FastAPI service, both on `retention/service.py` |
| `n8n/` | Weekly workflow |
| `reports/` | Saved results behind every number above |
| `tests/` | Tests, on fake data |

## Data source and license

Chen, D. (2012). *Online Retail II* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D. Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The data was cleaned as described above and is not included in this repository.
