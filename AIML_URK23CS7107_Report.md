# AIML_<URK23CS7107>_Report

## 1. Project Summary

This project built a small Python AI/ML system for Malligai Fibernet. It cleans customer data, compares churn models, classifies support tickets, and runs automated tests through GitHub Actions. Repository: https://github.com/kommareddydinesh/jrba-aiml-URK23CS7107

## 2. Data Cleaning and EDA

The customer data was prepared from a text-based CSV read, then whitespace was removed, plan and area names were standardized, fees and numeric fields were converted, invalid churn labels were excluded, duplicate customer IDs were removed, and invalid tenure rows were dropped. The EDA script produced one chart containing churn by payment mode and churn by support calls: [insert `out/eda.png` here].

| Cleaning category | Rows removed |
|---|---:|
| Invalid churn label | Insert measured result |
| Duplicate customer ID | Insert measured result |
| Tenure below one month | Insert measured result |
| Total | Insert measured result |

Three patterns to verify from the official run are the difference in churn across payment modes, the relationship between support calls and churn, and the distribution of missing average-speed values. One limitation is that the official `customers.csv` is not currently committed, so the measured rows removed, chart values, and patterns cannot be reported accurately yet. The available dataset is also limited to the recorded customer period and may not represent every future customer or area.

## 3. Churn Model and Fairness

The training screenshot should show `python train.py`: [insert screenshot here]. The script compared a most-frequent baseline, logistic regression, balanced logistic regression, and a depth-four decision tree. Based on the business cost of a missed churner, the balanced logistic regression is the preferred choice because it gives the minority churn class extra weight and should improve recall. Insert the verified accuracy, precision, recall, F1 score, and confusion matrix from the official run. `final_bill_raised` must be excluded because it is a possible post-outcome billing field rather than a safe predictor available before churn. This prevents a leakage model from appearing accurate only because it learned future information. Fairness results should be reported by `area_type`, including customer count, actual churn percentage, predicted churn percentage, and recall.

## 4. Ticket Classifier

The classifier uses TF-IDF with unigram and bigram features, followed by Multinomial Naive Bayes. Insert the official confusion matrix and macro-F1 score here: [insert screenshot or table]. Insert the top five learned words or phrases for billing, installation, no connection, and slow speed.

For error analysis, compare misclassified test tickets with their true labels and confidence scores. Tickets should be sent to a person when confidence is below 50 percent. Likely difficult cases contain short text, several possible categories, or words shared between classes. Report at least three examples and explain whether better wording, more examples, or category rules would reduce the confusion.

## 5. Bug Fix Summary

The hardest bug was ensuring customer cleaning rules did not change the source data while still handling duplicate IDs, unknown labels, whitespace, and invalid tenure values. I found it by reviewing the synthetic unit tests and confirming that the cleaned copy, labels, and split behavior matched the test expectations. The green GitHub Actions run is here: https://github.com/kommareddydinesh/jrba-aiml-URK23CS7107/actions/runs/49358531363

![Green GitHub Actions badge](https://github.com/kommareddydinesh/jrba-aiml-URK23CS7107/workflows/Python%20tests/badge.svg)

## 6. Next Improvements

I would compare probability calibration and tune the churn threshold using the actual cost of missed churners and unnecessary retention contacts. I would also expand the ticket data and test real support wording, especially mixed-language, short, and ambiguous requests.

## 7. AI Use Declaration

GitHub Copilot was used to draft Python code, tests, and this report structure. I reviewed assisted lines, retained fixed random splits and leakage-safe preprocessing, and relied on the automated tests and green Actions run rather than accepting generated code without verification. The remaining dataset values and screenshots must be replaced with results from the official CSV files before submission.
