# Summary Report: Credit Card Fraud Detection

## 1. Business problem and why accuracy fails
A digital payments company processes millions of transactions and only a tiny fraction is fraudulent. In the Kaggle dataset used here, 492 of 284,807 transactions (0.17%) are fraud. A model that always predicts "legitimate" would score 99.83% accuracy while catching **zero** fraud (Recall = 0). Accuracy therefore hides the real failure, so I used **PR-AUC**, Precision, Recall and F1 on the Fraud class, and I judged models by money saved, not by accuracy.

## 2. Imbalance handling
I took a stratified 50,000-row sample, split it 80/20 (stratified), engineered `Amount_log` and `Hour`, and scaled them using the training set only. Three training sets were compared: the original data with class weights, SMOTE (fraud raised to 10% of the majority) and random undersampling (10%). The test set was never resampled. For Logistic Regression the best strategy was **LR - SMOTE** (highest PR-AUC) and it was reused for the Random Forest. XGBoost used `scale_pos_weight` = 579 on the original data.

## 3. Model and threshold
I compared Logistic Regression, Random Forest, XGBoost baseline and XGBoost tuned with RandomizedSearchCV (best CV PR-AUC 0.539). The best model was **XGBoost Tuned** with a test PR-AUC of **0.566** (95% bootstrap interval 0.34 to 0.80, wide because the test set holds only 17 frauds). At the default 0.5 threshold it gives Precision 0.80 and Recall 0.47. At the F1-optimal threshold **0.239** it gives Precision 0.77, Recall 0.59 and F1 0.67. If the risk team requires Recall of at least 0.90, threshold 0.0000 gives Recall 0.94 with Precision 0.00. I recommend the F1-optimal threshold by default, letting the risk officer move along the Precision-Recall curve.

## 4. Cost-benefit result
With ₹4,500 per fraud and ₹150 per investigation, the model at the F1-optimal threshold creates a net benefit of about **₹215,250 per 50,000 transactions**, against an estimated loss of ₹382,500 with no model. Among the thresholds tested, the highest net benefit was at 0.20, which differs from the F1-optimal threshold, so business value, not F1, should drive the final choice.

## 5. Production improvements
* **Real-time scoring:** serve the pipeline behind a low-latency API.
* **Drift monitoring:** track PR-AUC, score distribution and fraud rate, and retrain when they shift.
* **Feedback loop:** feed analyst decisions and confirmed chargebacks back into training.
* **Better validation:** pick thresholds on validation data, use the full fraud class and time-based splits.
* **Tiered review:** auto-block very high scores, send medium scores to analysts.
