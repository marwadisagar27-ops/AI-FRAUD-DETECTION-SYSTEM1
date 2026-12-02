# Viva Questions and Answers

**Q1. What is the aim of your project?**

To classify a transaction as legitimate or fraudulent from nine attributes, and show the result in a web dashboard.

**Q2. Is your dataset real?**

No. It is synthetic and for education: 2,000 rows with 286 fraud cases (14.3%). The results do not show real-world performance.

**Q3. How did you generate the labels?**

A hidden risk score combines several signals, two combined effects and random noise. It is turned into a probability and each label is sampled from it, so the classes overlap.

**Q4. What is class imbalance?**

One class is much rarer than the other. A model can then get high accuracy by favouring the common class.

**Q5. How did you handle imbalance?**

With class_weight='balanced', a stratified split and fraud-focused metrics. I did not use oversampling such as SMOTE.

**Q6. Why is accuracy not enough?**

Predicting every test transaction as legitimate gives 343/400 = 85.8% accuracy, higher than my models, but finds no fraud.

**Q7. Define precision and recall.**

Precision = TP / (TP + FP): how many alerts are really fraud. Recall = TP / (TP + FN): how many frauds are caught.

**Q8. What is the F1-score?**

The harmonic mean of precision and recall: 2PR / (P + R).

**Q9. Explain your confusion matrix.**

For Logistic Regression: TN = 287, FP = 56, FN = 9, TP = 48.

**Q10. Your precision is only 0.46. Is that acceptable?**

It means more than half of alerts are false. It may be acceptable if an alert only triggers verification, but not automatic blocking. The right trade-off depends on business costs.

**Q11. What are ROC and AUC?**

The ROC curve plots true positive rate against false positive rate at all thresholds. AUC summarises ranking ability: 0.5 is random and 1.0 is perfect. Mine is 0.922. With imbalanced data, a precision-recall curve is also useful.

**Q12. Why did you choose Logistic Regression?**

It had the highest average of cross-validated fraud recall and F1 (0.737, against 0.702 for Random Forest and 0.614 for Decision Tree).

**Q13. Random Forest has higher test recall. Why not choose it?**

The selection rule uses training cross-validation. Choosing by test results would make the test estimate biased. The gap is one fraud case (49 against 48).

**Q14. Why might Logistic Regression beat Random Forest here?**

A likely reason is that the synthetic labels come mainly from an additive risk score, which suits a linear model. This may not hold for real data.

**Q15. What is cross-validation?**

The training data is split into five folds. The model trains on four and is checked on the fifth, five times, and the scores are averaged.

**Q16. What does stratification do?**

It keeps about the same fraud proportion in each split.

**Q17. What is data leakage and how did you prevent it?**

Information from evaluation data influencing training. Encoders and scalers are fitted inside the pipeline on training folds only, and Transaction_ID is excluded. One caveat: I added the log transform after viewing early test results, so final test figures may be slightly optimistic.

**Q18. What is one-hot encoding?**

Each category becomes its own 0/1 column, so no false order is introduced. Unknown categories are ignored by the encoder, and my input validation rejects them earlier.

**Q19. Why scale features only for Logistic Regression?**

Its optimisation and regularisation are sensitive to feature scale. Tree splits compare thresholds, so scaling is not needed.

**Q20. Why log-transform the amounts?**

Amounts are strongly right-skewed. The log reduces the influence of very large values on the linear model. log1p computes log(1 + x).

**Q21. How does Logistic Regression work?**

It applies the sigmoid function to a weighted sum of features to produce a value between 0 and 1.

**Q22. How does a Decision Tree choose splits?**

Here it chooses the split that most reduces weighted Gini impurity.

**Q23. How does Random Forest reduce overfitting?**

It averages many trees trained on bootstrap samples with random feature subsets, which usually lowers variance.

**Q24. Why save the whole pipeline?**

So prediction uses exactly the same encoding, transformation, scaling and column handling as training.

**Q25. What is Joblib? Is loading a .pkl safe?**

A library that saves and loads Python objects efficiently. Loading an untrusted pickle can execute code, so load only trusted files.

**Q26. What happens if a user enters invalid values?**

Validation rejects missing, non-numeric, infinite, out-of-range or unknown values with a clear message. Values outside the training range give a warning.

**Q27. Is 90% fraud probability a real 90% chance?**

No. Class weighting shifts the scores and they were not calibrated.

**Q28. What changes if the threshold is lowered?**

More transactions are flagged. Recall stays the same or rises, false positives stay the same or rise, and precision often falls. The threshold should be tuned on validation data, not the test set.

**Q29. What are the main limitations?**

Synthetic data, few test frauds, many false alerts, random rather than time-based split, no tuning or calibration, and no production security or monitoring.
