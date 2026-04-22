# Product Memo

TO: VP of Product  
FROM: Data Analyst  
DATE: 2026-04-21  
RE: Google Play Store - App Quality and Retention Signals Analysis

## Situation
I analyzed Google Play Store app metadata and user reviews to understand what most strongly shapes app quality perception. The goal was to identify where portfolio decisions on updates, category focus, and review monitoring could improve rating health at scale.

## Findings
- Apps updated within the last 3 months average 4.25 stars, versus 4.05 for apps untouched for 2 or more years, a 0.19-point gap.
- Apps in the 10M+ install tier average 4.32 stars versus 4.10 for apps below 100K installs, a 0.22-point gap in favor of the largest products.
- Game shows the biggest rating-sentiment mismatch: 4.40 average rating but only 0.058 average sentiment.
- Only 30.5% of apps land in the Star Apps segment, while 14.8% sit in the Declining Apps bucket, suggesting a meaningful share of scale is tied to aging products.

## Recommendations
- Prioritize update cadence for stale apps with real scale: recently updated apps hold a 0.19-point rating advantage over apps that have been idle for 2 or more years.
- Use review text as a standing product health signal in Game and other mismatch categories, because written feedback is deteriorating before ratings visibly collapse.
- Audit high-scale portfolios such as Communication for Declining Apps and apply the operating habits from Tier 1 products that are sustaining both reach and quality.

## Limitations
This dataset captures app attributes and review language, but it does not include event-level usage data such as sessions, retention, churn, or feature adoption. That means installs and review counts act as engagement proxies rather than direct behavioral evidence, and we cannot separate user acquisition effects from product quality effects.

## Next Steps
With two more weeks and access to session data, I would build retention cohorts by category and install tier, isolate the onboarding and feature funnels for low-sentiment apps, and measure whether update cadence changes lead to better downstream retention or only short-term rating lifts.
