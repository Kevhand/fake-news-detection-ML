# 1) Introduction
This project focuses on fake news classification, where news articles are classified as real or fake. Fake news detection is important to prevent the spread of misinformation and maintain the reliability of information sources. The model is trained using the FakeNewsNet dataset from Kaggle.

# 2) Baseline Model
The initial model used was Logistic Regression, a supervised learning algorithm suitable for binary classification tasks. Text data was converted into numerical form using TF-IDF vectorization.

Since this is a fake news classification problem, both false negatives (missing fake news) and false positives (incorrectly labeling real news as fake) are critical. Therefore, evaluation was based on precision, recall, and F1-score, with a focus on maintaining a balance between precision and recall.

The baseline results using Logistic Regression were:

### Real News (0):
- Precision: 0.84, Recall: 0.96, F1-score: 0.89
### Fake News (1):
- Precision: 0.77, Recall: 0.43, F1-score: 0.55

To improve performance, ensemble models were explored:

## Random Forest (100 estimators)
- Fake News (1): Precision: 0.72, Recall: 0.51, F1-score: 0.60
- Real News (0): Precision: 0.85, Recall: 0.93, F1-score: 0.89
## XGBoost
Fake News (1): Precision: 0.79, Recall: 0.32, F1-score: 0.46
Real News (0): Precision: 0.82, Recall: 0.97, F1-score: 0.89

# 3) Handling Class Imbalance
The dataset is imbalanced, with significantly more real news samples than fake news. This caused models to become biased toward predicting real news, leading to poor recall for fake news.

## To address this:

- In Logistic Regression, the class_weight='balanced' parameter was used, which assigns higher importance to the minority class. This helped improve the model’s ability to detect fake news while   maintaining a reasonable balance between precision and recall.
- In XGBoost, the scale_pos_weight parameter was used to handle imbalance. Since this parameter increases the weight of the positive class, the labels were flipped so that fake news became the positive class. This ensured that the model focused more on detecting fake news.

## After applying this:

- Fake news recall improved significantly (from ~0.43 to above 0.60)
- Precision slightly decreased (~0.61), but overall balance improved
- The model was able to detect more fake news, which was the primary goal


# 4) Hyperparameter Tuning
To further improve model performance, hyperparameter tuning was performed using GridSearchCV along with a Pipeline to jointly optimize TF-IDF features and the XGBoost model.

## The following parameters were tuned:

### Model Parameters:
- n_estimators: [100, 200, 300] (number of trees)
- learning_rate: [0.01, 0.1, 0.2] (step size for updates)
- max_depth: [5, 7] (tree complexity)
#### TF-IDF Parameters:
- max_features: [5000, 10000] (vocabulary size)
- ngram_range: [(1,2)] (including word pairs)
- min_df: [2] (removing rare/noisy words)

## Additionally, threshold tuning was performed with values:
- 0.3, 0.4, 0.5, 0.6, 0.7 to analyze precision–recall trade-offs.

## Two scoring strategies were tested:

- f1_macro (treats both classes equally)
- f1_weighted (accounts for class imbalance)

## Observations
- With f1_macro, the model became overly biased toward fake news, sometimes predicting all samples as fake, resulting in very low accuracy (~24%) and poor real-world usability.
- With f1_weighted, the model became too conservative, favoring real news and significantly reducing recall for fake news.

### Threshold tuning showed expected trade-offs:
- Lower threshold → higher recall but very low precision
- Higher threshold → higher precision but extremely low recall

## Conclusion
Despite extensive tuning:
- Fake news recall did not improve meaningfully
- Precision–recall balance worsened compared to earlier models
- The tuned pipeline model was less effective than the simpler XGBoost model with class imbalance handling

**This shows that hyperparameter tuning and feature optimization do not always guarantee better performance, especially when the model already captures the key patterns.**

# 5) Final Conclusion & Key Insights

Among all models tested, Logistic Regression with class_weight='balanced' performed the best overall, achieving a strong balance between precision and recall for fake news detection.

- Fake News (1): Precision: 0.61, Recall: 0.71, F1-score: 0.66
- Real News (0): Precision: 0.90, Recall: 0.85, F1-score: 0.88

This model was able to detect a high proportion of fake news (good recall) while maintaining reasonable confidence in its predictions (precision above 0.6), making it suitable for real-world scenarios where both false negatives and false positives are important.

## Model Comparison Insights
- **Random Forest (100 estimators)**
  Provided higher precision for fake news (~0.72) but significantly lower recall (~0.50), meaning it missed many fake news instances. It is suitable when precision is prioritized over recall.
- **XGBoost (with class imbalance handling)**
  Achieved a moderate balance (precision ~0.57, recall ~0.60) but did not outperform Logistic Regression in overall trade-off.
- **XGBoost with Hyperparameter Tuning**
  Performed poorly, often improving one metric at the cost of another. In some cases, the model became unstable or biased toward one class.
## Key Learnings
- Balanced performance is more important than optimizing a single metric
- Handling class imbalance is critical for real-world classification tasks
- Hyperparameter tuning does not always improve performance
- Simpler models can outperform complex models when properly tuned
- Threshold tuning has limits if model probabilities are not well separated

