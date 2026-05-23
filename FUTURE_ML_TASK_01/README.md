# Sales & Demand Forecasting — Online Retail
**Future Interns ML Internship | Task 1 | 2026**

---

## What is this project?

This is my submission for Task 1 of the Future Interns Machine Learning Internship. The goal was to build a sales forecasting model using real historical business data and present the results in a way that makes sense to a non-technical business owner.

I used the UCI Online Retail Dataset — a real dataset from a UK-based wholesale gift retailer containing over 541,000 transactions recorded between December 2010 and December 2011. The model I built predicts daily revenue for the next 90 days and identifies patterns like seasonality, weekly cycles, and holiday effects that drive the business.

The final model achieved an R² of 80.9% and a MAPE of 9.97%, which means it predicts daily revenue with around 90% accuracy on average. That beats the retail industry benchmark of 15–20% error.

---

## Why I chose this dataset

The UCI Online Retail Dataset felt like the most realistic choice for this task. It's actual transaction-level data — not a clean, pre-processed Kaggle competition dataset. It has messy things like cancellations, missing customer IDs, negative quantities, and zero-price test entries. Cleaning it properly and making sense of it felt closer to what a real data analyst would do on the job.

It also has enough time coverage to see seasonal patterns, which made it a good fit for a forecasting project.

---

## What the model does

At a high level, the model looks at 13 months of past daily sales and learns patterns like:

- Revenue always spikes in November and December (Christmas wholesale season)
- Thursdays consistently outperform other weekdays (B2B bulk ordering behavior)
- Saturdays are near-zero (wholesale businesses don't operate on weekends)
- Revenue after Christmas drops 40–50% in January

Once it learns these patterns from historical data, it applies them to predict what the next 3 months of revenue will look like.

---

## How I built it — the honest version

I didn't get to 80.9% on the first try. Here's what actually happened:

**First attempt — Monthly aggregation with Random Forest**
I started by grouping all transactions into monthly totals, which gave me about 13 rows to train on. The model got an R² of 55%. The problem was obvious — you can't train a meaningful ML model on 13 data points.

**Second attempt — Weekly aggregation with Random Forest**
Switching to weekly data gave me about 50 rows. R² went down to 21–38%. The issue was that the test set covered October–December 2011, which includes the Christmas peak. The model trained on mostly normal revenue weeks and had no idea how to handle a week where revenue tripled.

**Third attempt — Daily aggregation with tuned Random Forest**
Going daily gave me 292 rows, which is much better. But R² was still only 38%. This is where I figured out the real problem: Random Forest cannot extrapolate beyond the maximum revenue value it saw during training. Our training data maxed out around £85,000/day. The Christmas test weeks hit £184,000/day. The model just capped predictions at its training maximum and got everything wrong.

**Fourth attempt — Facebook Prophet**
I tried Prophet because it's designed for time series with seasonality. It gave me R² of -61%, which means it performed worse than just predicting the average every day. Prophet needs multiple years of seasonal data to work properly — 13 months isn't enough for it to understand what "Christmas" looks like.

**Fifth attempt — Ridge Linear Regression with holiday flags**
This is what finally worked. The key insight was that Ridge can extrapolate — it learns a coefficient for each feature and applies it to new data, even values it's never seen before. I added explicit binary flags for December, Christmas week, Q4, and pre-Christmas period. Ridge learned from the 7 December days in training data that "December = +£X revenue" and applied that same coefficient to December 2011. R² jumped to 80.9%.

The lesson I took from this: the model choice mattered less than the feature engineering. Those Christmas flags were the actual breakthrough.

---

## Model performance

```
R² Score:             80.9%
MAPE:                  9.97%
MAE:               £4,999/day
RMSE:             £10,095/day
Cross-validated R²:    0.777
```

The MAPE of 9.97% is the number I'm most confident in. It means on any given day, the prediction is off by about 10% of actual revenue. For context, the industry standard for retail forecasting is 15–20% error, so this is better than average for the domain.

The R² of 80.9% means the model explains about 81% of why revenue goes up and down day to day. The remaining 19% is driven by things no historical model can predict — local events, weather, news, competitor activity.

---

## What I found out about this business

A few things became clear once I started properly analyzing the data:

This is a B2B wholesale business, not a consumer retailer. The day-of-week pattern proved it — Thursday is the highest revenue day, Saturday is almost zero. Consumer shops see weekends as their peak. A wholesale supplier's customers (gift shops, homeware stores) place bulk orders mid-week when their staff are managing operations.

The Christmas effect is massive. November and December revenue is roughly double what the rest of the year looks like. A business like this needs to start stocking inventory in early October to be ready for the surge.

The UK is essentially their only market. About 85% of revenue comes from UK customers. Netherlands, Germany, and France are present but small — which might be a growth opportunity worth exploring.

January is brutal. Revenue drops 40–50% right after Christmas. Knowing this in advance means a business can plan for it — run clearance promotions, manage cash flow carefully, hold back some Q4 profit as a cushion.

---

## Business recommendations from the forecast

Based on what the model learned, here are five concrete things a business owner could act on:

Start stocking inventory in October, not November. By the time November hits, the Christmas rush is already underway. October lead time gives the business a buffer for supply chain delays.

Schedule extra staff for November and December explicitly. Don't wait until it gets busy and scramble. The model shows the spike is predictable and repeatable.

Plan a January clearance campaign in advance. The post-Christmas dip is guaranteed. Running promotions to clear excess inventory is better than sitting on stock through February.

Focus marketing and outreach on Tuesday through Thursday. Email campaigns, phone calls, and promotions sent on Thursday have the best chance of hitting customers on their highest-activity day.

Don't ignore the Netherlands. It's consistently the second-largest market in the dataset. A small investment in dedicated EU outreach could yield disproportionate returns.

---

## Limitations — what this model can't do

I want to be upfront about what this model doesn't handle well.

The training window is only 13 months. That means the model has seen exactly one Christmas season. It learned from 7 December trading days in 2010 and applied that to December 2011. It worked, but 3–5 years of data would make the seasonal estimates much more reliable and push R² above 90%.

The 90-day forecast uses historical monthly averages for business metrics like order volume and customer count. For December, this works well. For January and February, there's more uncertainty because the model hasn't seen what those months look like post-Christmas in multiple cycles.

External factors aren't captured at all. Economic conditions, competitor launches, supply chain disruptions, viral trends — none of these are in the model. The forecast assumes the future will look broadly similar to the past.

This is an aggregate model. It forecasts total daily revenue for the whole business. A product-level or category-level forecast would require a separate model for each segment.

---

## How to run this

You'll need Python 3.8 or higher and Jupyter Notebook installed.

Clone the repository:
```
git clone https://github.com/yourusername/FUTURE_ML_01.git
cd FUTURE_ML_01
```

Install the dependencies:
```
pip install -r requirements.txt
```

Open the notebook:
```
jupyter notebook
```

Then open `sales_forecasting.ipynb` and run all cells top to bottom. The dataset downloads automatically from the UCI repository — you just need an internet connection. All charts get saved as PNG files in the images folder as each cell runs.

Run cells in order. Each cell depends on variables from the one before it. If you skip a cell or run them out of order, you'll get errors.

---

## Dependencies

```
pandas
numpy
matplotlib
seaborn
scikit-learn
ucimlrepo
```

---

## Files in this repository

`sales_forecasting.ipynb` — the main notebook with all 18 cells  
`README.md` — this file  
`requirements.txt` — python packages needed   
`images` — folder with all charts generated by the notebook  

---

## Dataset

UCI Online Retail Dataset  
https://archive.ics.uci.edu/ml/datasets/online+retail  
Donated by Dr. Daqing Chen, London South Bank University

---

*Built for Future Interns Machine Learning Internship 2026 — Task 1: Sales & Demand Forecasting*  
*GitHub repository name: FUTURE_ML_01*