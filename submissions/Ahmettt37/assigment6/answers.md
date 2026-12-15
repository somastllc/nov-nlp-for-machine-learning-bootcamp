Part A – Research: Sentiment Analysis and Text-Based Rating Prediction
Introduction
Sentiment analysis and review-rating prediction are related Natural Language Processing (NLP) tasks. Both examine language written by people, but they do not always produce the same kind of output. A sentiment system may identify whether an opinion is positive or negative, while a rating-prediction system may estimate a numerical score such as 1–5 stars or 1–10 points. This report explains the main concepts, models, evaluation measures, challenges, and a published case study.


1. Definition and Levels of Sentiment Analysis
Sentiment analysis, also called opinion mining, is the computational study of opinions, emotions, attitudes, and evaluations expressed in text about an entity, such as a product, service, person, or event. It uses NLP and machine-learning methods to extract useful information from written feedback. Businesses can use it to understand customer satisfaction, identify recurring complaints, and monitor how people respond to their services (Ligthart et al., 2021).

There are three commonly discussed levels:
1.1 Document-level sentiment analysis
Document-level analysis assigns an overall sentiment to a complete document, such as one hotel review, product review, or social-media post. It is most appropriate when the document mainly expresses one general opinion. It does not explain which individual product features caused that opinion.

Real-life example: A guest writes a hotel review saying that the room was comfortable, the staff were welcoming, and the breakfast was excellent. A document-level system may classify the complete review as positive.
1.2 Sentence-level sentiment analysis
Sentence-level analysis identifies the sentiment expressed by each sentence rather than assigning only one label to the entire document. It is useful when a review contains different opinions.

Real-life example: Consider these sentences from a hotel review:
- “The room was clean and comfortable.” — Positive.
- “The restaurant service was very slow.” — Negative.
- “The hotel is close to the airport.” — Neutral or factual.
A sentence-level system can preserve these differences instead of reducing the complete review to one label.
1.3 Aspect-based sentiment analysis
Aspect-based sentiment analysis (ABSA) identifies the particular feature or aspect being discussed and the sentiment expressed about that feature. Aspects may include price, room cleanliness, food quality, delivery, battery life, or customer service.

Real-life example: A guest writes: “The hotel room was excellent, but the breakfast was disappointing.”
Aspect	Sentiment
Hotel room	Positive
Breakfast	Negative
ABSA gives a business more actionable information than a single overall label because it identifies both what customers like and what they want improved (Liu, 2012; Ligthart et al., 2021).
2. Classification and Regression
Classification is a supervised-learning task in which a model predicts a category or class. Examples include positive/negative/neutral sentiment, spam/not spam, and satisfied/unsatisfied.

Regression is a supervised-learning task in which a model predicts a numerical quantity. Examples include predicting a house price, delivery time, or a customer's review score.
Point of comparison	Classification	Regression
Predicted output	A class or category	A numerical value
Example sentiment target	Positive, negative, neutral	Review score such as 1–10
Common evaluation measures	Accuracy, precision, recall, F1-score	MAE, RMSE, R²
Typical models	Logistic Regression, Naive Bayes, classifiers	Linear Regression, Ridge, Random Forest Regressor
When should a sentiment task predict a class or a number?
A sentiment task should predict a class when the practical question is categorical. For example, a hotel may want to flag reviews as positive, neutral, or negative so that staff can quickly identify complaints.

It should predict a number when the goal is to estimate the intensity or level of an opinion. For example, a system may predict the reviewer's likely rating on a 1–10 scale. A numerical prediction can distinguish between a mildly positive review and a very positive one, although the model's estimate may not exactly match a reviewer's personal rating.
Ordinal targets such as star ratings
Star ratings are ordinal because their order matters: five stars indicate a higher rating than four stars, and four stars are higher than three. However, the distance between adjacent stars is not guaranteed to represent exactly the same difference in satisfaction for every reviewer.

A star-rating task can therefore be treated as classification or regression, depending on the objective:
- Classification: Predict one of the allowed categories, such as 1, 2, 3, 4, or 5 stars. The output is guaranteed to be one of the categories, but ordinary classification may treat a prediction of 1 star for a true 5-star review as no more structurally wrong than a prediction of 4 stars.
- Regression: Predict a numerical score, such as 3.7 stars. This allows the model to express intermediate values and supports distance-based measures such as MAE. However, predictions may need to be rounded or clipped to the allowed rating range.
The choice should reflect how the predictions will be used. If the business needs an exact star category, classification or ordinal classification may be suitable. If it needs an estimated score and wants to measure how far predictions are from actual ratings, regression is a reasonable choice.
3. Linear Regression with TF-IDF Features
Linear Regression predicts a numerical target by learning a coefficient for each input feature. In text regression, the original review cannot be used directly as a mathematical input, so it must first be converted into numbers.

TF-IDF (Term Frequency–Inverse Document Frequency) represents a document using numerical weights for words or word combinations. Term frequency measures how often a term appears in a document, while inverse document frequency reduces the influence of terms that occur in many documents. The resulting representation is usually sparse: most documents contain only a small fraction of all terms in the vocabulary.

For example, a hotel-review vocabulary might contain terms such as clean, friendly, breakfast, noisy, and comfortable. TF-IDF converts a review into a vector of weights for these terms. Linear Regression then learns how each feature is associated with the numerical rating.

The prediction can be represented as:
\[
\hat{y} = b_0 + b_1x_1 + b_2x_2 + \cdots + b_px_p
\]
Here:
- \(\hat{y}\) is the predicted rating.
- \(b_0\) is the intercept.
- \(x_j\) is the TF-IDF value of feature \(j\).
- \(b_j\) is the learned coefficient for that feature.
- \(p\) is the number of text features.
A positive coefficient means that, while holding the other represented features constant, a higher value for that feature pushes the prediction upward. A negative coefficient pushes it downward. These are learned statistical associations, not proof that a particular word causes a rating.
Why can it overfit when there are more features than training examples?
Text vocabularies can be very large. A dataset may contain thousands or tens of thousands of distinct words and word pairs, while the training set contains fewer reviews. When the number of features is greater than the number of training examples, ordinary least squares may have many possible coefficient combinations that fit the training data very closely.

This makes it possible for the model to learn accidental patterns, rare words, or noise rather than relationships that generalize to new reviews. As a result, training error can be very low while test error is much higher. This is called overfitting. Regularization, feature selection, more training data, and careful validation can help reduce the problem (scikit-learn, “Linear Models”).
4. Regularization: Ridge and Lasso
Regularization is a technique that discourages a model from using excessively large coefficients. It adds a penalty to the model's training objective. The aim is to reduce sensitivity to unusual training examples and improve performance on unseen data.
4.1 Ridge Regression (L2)
Ridge Regression adds the sum of squared coefficients to the ordinary least-squares objective:
\[
\text{Ridge Loss} =
\sum_{i=1}^{n}(y_i-\hat{y}_i)^2
+\alpha\sum_{j=1}^{p}b_j^2
\]
The parameter alpha controls the strength of the penalty:
- A small alpha applies weaker regularization, allowing coefficients to remain larger.
- A larger alpha applies stronger regularization and pushes coefficients closer to zero.
- If alpha is zero, the penalty disappears and the objective becomes ordinary least squares.
Ridge generally shrinks coefficients but does not usually make them exactly zero. This can be useful in text data, where many correlated words or phrases may carry overlapping information. Alpha should be selected using validation data or cross-validation, not by choosing the value that gives the best result on the test set (scikit-learn, “Ridge”).
4.2 Lasso Regression (L1)
Lasso adds the sum of the absolute values of the coefficients:
\[
\text{Lasso Loss} =
\sum_{i=1}^{n}(y_i-\hat{y}_i)^2
+\alpha\sum_{j=1}^{p}|b_j|
\]
Lasso can shrink some coefficients all the way to exactly zero. This means it can perform a form of automatic feature selection by removing some features from the model.
Ridge versus Lasso
Feature	Ridge (L2)	Lasso (L1)
Penalty	Sum of squared coefficients	Sum of absolute coefficients
Coefficients	Usually shrinks them toward zero	Can make some exactly zero
Feature selection	Usually retains all features	Can remove less useful features
Useful situation	Many correlated features may all contribute	A smaller set of features may be preferable
Neither method is always best. Ridge can be a strong choice when many text features have small, overlapping contributions. Lasso can be useful when a sparse model is desirable. The regularization strength should be tuned using training/validation data.
5. MAE, RMSE, R², and Baselines
Regression metrics measure different aspects of prediction quality. They should be calculated on data that was not used to fit the model, such as a held-out test set.
5.1 Mean Absolute Error (MAE)
MAE is the average absolute difference between actual and predicted values:
\[
\text{MAE}=\frac{1}{n}\sum_{i=1}^{n}|y_i-\hat{y}_i|
\]
It is easy to interpret because it uses the same units as the target. If the target is a hotel rating and MAE is 0.8, the model's predictions are wrong by 0.8 rating points on average, in absolute terms.
5.2 Root Mean Squared Error (RMSE)
RMSE is the square root of the average squared prediction error:
\[
\text{RMSE}=
\sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}
\]
RMSE uses the same units as the target, but squaring the errors gives larger mistakes more influence. It is especially useful when large prediction errors are particularly undesirable. For example, a hotel may consider predicting a very unhappy guest as extremely satisfied much worse than making several small rating errors. In that situation, RMSE can reveal large mistakes more strongly than MAE.
5.3 R-squared (R²)
R², also called the coefficient of determination, compares the model's squared prediction errors with the variation in the actual target values:
\[
R^2 =
1-\frac{\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}
{\sum_{i=1}^{n}(y_i-\bar{y})^2}
\]
Here, \(\bar{y}\) is the mean of the actual target values in the evaluation set.
- R² = 1: Perfect predictions.
- R² = 0: The model performs like a predictor that always uses the evaluation-set mean, in terms of squared error.
- R² < 0: The model performs worse than that mean-based reference on the evaluation data.
A negative R² does not mean that the model predicts negative ratings. It means its squared errors are larger than the errors from the mean reference predictor.
5.4 Why compare with a baseline?
A baseline is a simple reference model that provides a minimum standard for comparison. For rating regression, useful baselines include always predicting the mean training rating or always predicting the median training rating.

A complicated model is not automatically useful just because it produces predictions. If it cannot outperform a simple baseline on unseen data, its extra complexity may not be justified. Baselines also help researchers determine whether text features provide genuine predictive value. The baseline must be calculated using the training data only; using the test labels to construct it would leak information from the evaluation set.
6. Main Challenges in Sentiment Analysis
Sentiment analysis is difficult because people do not always express opinions using simple positive or negative words. Meaning depends on word order, context, writing style, the subject being discussed, and sometimes information outside the text itself.
6.1 Negation
Negation occurs when a word such as “not,” “never,” or “didn't” changes the meaning of another expression.

Example: “The room was clean” is positive, but “The room was not clean” is negative. A basic model that considers only the word clean may miss this change.

One handling method — negation tagging: A system can mark words that occur within a defined window after a negation word and before punctuation. For example:
- Original: The room was not clean
- Tagged representation: The room was not NOT_clean
This creates a different feature for NOT_clean, helping a model distinguish it from clean. Pang, Lee, and Vaithyanathan (2002) studied a similar technique by adding a negation tag to words between a negation cue and the next punctuation mark.

Limitation: A fixed tagging window is not a full understanding of language. It may tag too many or too few words, fail with long-distance grammatical relationships, and struggle with phrases such as “I can't say the room wasn't clean.” More advanced context-aware language models can capture some of these relationships, but they can still make mistakes.
6.2 Mixed opinions
A review can contain positive and negative opinions at the same time.

Example: “The staff were friendly, but the room was noisy and the breakfast was expensive.”

A document-level model may return one overall label and hide the fact that the guest liked the staff but disliked the room and breakfast. Sentence-level or aspect-based analysis can preserve these separate opinions.
6.3 Sarcasm and irony
Sarcasm occurs when the intended meaning differs from the literal words, often to criticize or express frustration.

Example: “Wonderful, another two-hour wait for room service!”

The word “Wonderful” is normally positive, but the full sentence communicates dissatisfaction. A simple word-count or dictionary-based approach may classify it incorrectly. Recognizing sarcasm often requires context, tone, and knowledge of the situation (Ligthart et al., 2021).
6.4 Domain differences
Words can express different sentiments in different subject areas. A word that is positive in one domain may be negative or neutral in another.

Example: “Unpredictable” may be positive when describing an exciting film plot, but negative when describing a hotel's internet connection or a delivery service.

A model trained on movie reviews may therefore perform poorly on hotel reviews. Domain-specific training data, fine-tuning, and domain adaptation can help, but they require suitable examples from the target domain. A systematic review of sentiment-analysis research identifies domain dependency as a recurring challenge (Ligthart et al., 2021).
7. Case Study: Predicting Review Ratings from Review Text
7.1 Research paper
A relevant research study is:

Zhang, W., Yuan, Q., Han, J., and Wang, J. (2016). “Collaborative Multi-Level Embedding Learning from Reviews for Rating Prediction.” Proceedings of the Twenty-Fifth International Joint Conference on Artificial Intelligence (IJCAI), pages 2986–2991.

The paper studies personalized review-based rating prediction: estimating a user's rating for an item by learning from review text and rating histories.
7.2 Data
The researchers evaluated their approach on three publicly available review datasets:
Dataset	Users	Items	Reviews
Food	1,635	510	34,431
Video	2,674	2,791	135,765
Beer	8,848	11,190	1,343,985
The researchers converted review text to lowercase and removed reviews that were too short. They split the data into training, validation, and test portions in a 70:10:20 ratio. They repeated the procedure five times and reported average results.
7.3 Text features and models
The proposed Collaborative Multi-Level Embedding (CMLE) method learns representations of reviews using word embeddings. It uses surrounding words to capture local context, then connects review representations with user and item representations. Finally, it uses a matrix-factorization component to predict ratings.

The researchers compared CMLE with several approaches:
- GloAve: predicts using the mean of historical ratings.
- ItemKNN: an item-based collaborative-filtering method.
- PMF: probabilistic matrix factorization.
- HFT: a model that connects review topics with rating-related user or item factors.
- TopicMF: combines topic modeling and matrix factorization.
- JMARS: models aspects, sentiment, and background words.
- BMF: a biased matrix-factorization method.
- CMLE: the proposed multi-level word-embedding and rating-prediction approach.
This is not a simple TF-IDF plus Linear Regression experiment. It is a more advanced method that combines contextual word embeddings with collaborative filtering.
7.4 Results
The paper reports Mean Squared Error (MSE) and Mean Absolute Error (MAE). Lower values indicate better predictions.
Model	Food MSE	Food MAE	Video MSE	Video MAE	Beer MSE	Beer MAE
GloAve	1.4566	0.9452	1.7431	1.0990	0.4829	0.5313
ItemKNN	0.4585	0.3907	1.3101	0.8679	0.4185	0.4725
PMF	1.0389	0.7924	1.2343	0.8492	0.3518	0.4540
HFT	0.5432	0.4511	1.2973	0.8829	0.3439	0.4403
TopicMF	0.4956	0.4283	1.2817	0.8747	0.3420	0.4386
JMARS	0.4961	0.4286	1.2430	0.8561	0.3462	0.4427
BMF	0.4271	0.3852	1.1556	0.8116	0.3391	0.4363
CMLE	0.4081	0.3738	1.1342	0.7984	0.3312	0.4311
CMLE achieved the lowest MSE and MAE among the listed methods on all three datasets. The authors report that its improvements over the compared methods were statistically significant under a t-test. For example, on the Food dataset, CMLE achieved an MAE of 0.3738, compared with 0.3852 for BMF. On the Video dataset, CMLE achieved an MAE of 0.7984, compared with 0.8116 for BMF.
7.5 What can be learned from this case study?
The study demonstrates that review text contains information that can help predict numerical ratings. It also shows why word context matters: the word “good” is usually positive, but “not good” has the opposite meaning. A method that represents words in context can capture relationships that a simple word-count representation may miss.

The study is also a reminder that model performance should be evaluated against several relevant baselines on held-out data. Its results do not mean CMLE will always be best for every dataset. Performance depends on the domain, data quality, rating patterns, and evaluation design.
Conclusion
Sentiment analysis can be performed at document, sentence, or aspect level, depending on how much detail is required. Classification is appropriate when the desired output is a category, while regression is useful when the goal is to estimate a numerical score. TF-IDF combined with Linear Regression provides a straightforward way to predict review ratings, but high-dimensional text features can cause overfitting. Ridge and Lasso reduce this risk through regularization. MAE, RMSE, and R² provide complementary ways to evaluate regression models, and simple baselines are essential for judging whether a model adds value. Finally, negation, mixed opinions, sarcasm, and domain differences show why understanding sentiment requires more than counting positive and negative words.
References
1. Ligthart, A., Catal, C., and Tekinerdogan, B. (2021). “Systematic reviews in sentiment analysis: a tertiary study.” Artificial Intelligence Review, 54, 4997–5053. https://doi.org/10.1007/s10462-021-09973-3
2. Liu, B. (2012). Sentiment Analysis and Opinion Mining. Morgan & Claypool Publishers. https://www.cs.uic.edu/~liub/FBS/SentimentAnalysis-and-OpinionMining.pdf
3. Pang, B., Lee, L., and Vaithyanathan, S. (2002). “Thumbs up? Sentiment Classification using Machine Learning Techniques.” Proceedings of EMNLP 2002, 79–86. https://doi.org/10.3115/1118693.1118704
4. scikit-learn developers. “Linear Models.” scikit-learn documentation. https://scikit-learn.org/stable/modules/linear_model.html
5. scikit-learn developers. “Ridge.” scikit-learn API documentation. https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html
6. scikit-learn developers. “Metrics and scoring: quantifying the quality of predictions.” scikit-learn documentation. https://scikit-learn.org/stable/modules/model_evaluation.html
7. Zhang, W., Yuan, Q., Han, J., and Wang, J. (2016). “Collaborative Multi-Level Embedding Learning from Reviews for Rating Prediction.” Proceedings of the Twenty-Fifth International Joint Conference on Artificial Intelligence, 2986–2991. https://ijcai.org/proceedings/2016/424
8. McAuley, J. J., and Leskovec, J. (2013). “Hidden Factors and Hidden Topics: Understanding Rating Dimensions with Review Text.” Proceedings of the 7th ACM Conference on Recommender Systems, 165–172. https://doi.org/10.1145/2507157.2507163




# Part B – Practical: Hotel Reviews Regression

## Task 2 – Load Data and Split

The dataset was divided into training and testing sets using `test_size=0.2` and `random_state=7`.

- Training samples: 23,503
- Testing samples: 5,876
- Training mean score: 8.3683
- Testing mean score: 8.3821

Stratification was not used because `Reviewer_Score` is a continuous numerical target. Stratification is normally used in classification to preserve class proportions.

## Task 3 – Baselines

Two baseline models were created using the training labels.

| Baseline | Test MAE | Test RMSE |
|---|---:|---:|
| Mean baseline | 1.3149 | 1.6445 |
| Median baseline | 1.2569 | 1.6968 |

The median baseline performed better because it had a lower MAE. This means its predictions were closer to the actual scores on average.

## Task 4 – Five Regression Models

Five regression models were trained using TF-IDF features.

| Model | Training MAE | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|---:|
| Linear Regression | 0.0298 | 2.0025 | 2.5998 | -1.4994 |
| Ridge α=0.1 | 0.2643 | 1.0075 | 1.3048 | 0.3704 |
| Ridge α=1 | 0.6004 | 0.8971 | 1.1765 | 0.4881 |
| Ridge α=10 | 0.8902 | 0.9430 | 1.2319 | 0.4388 |
| Ridge α=1 with stopwords | 0.6334 | 0.9304 | 1.2195 | 0.4501 |

Ridge Regression with alpha=1 performed best because it achieved the lowest test MAE and RMSE and the highest R² among the five models.

## Task 5 – Model Comparison and Overfitting

Linear Regression had the largest training-test MAE gap of 1.9727. Its training MAE was only 0.0298, but its test MAE increased to 2.0025. This indicates strong overfitting because the model performed very well on training data but poorly on unseen data.

Ridge Regression with alpha=1 had a much smaller MAE gap of 0.2966, showing better generalization.

## Task 6 – Calculate Metrics by Hand

The first five test predictions were used to calculate the errors manually.

The formulas are:

- Error = Predicted score − Actual score
- Absolute Error = |Predicted score − Actual score|
- Squared Error = (Predicted score − Actual score)²
- MAE = Sum of absolute errors / Number of predictions
- RMSE = Square root of (Sum of squared errors / Number of predictions)

The manual results were:

- Sum of absolute errors: 6.7596
- Manual MAE: 1.3519
- Manual RMSE: 1.7217

Both manual calculations matched the Scikit-learn results. This confirms that the metric formulas were applied correctly.

## Task 7 – Clip Predictions

The original Model 3 predictions ranged from 1.7471 to 11.6000. However, the actual hotel scores range from 2.5 to 10.

Predictions were therefore clipped to the valid score range of 2.5–10.

After clipping:

- MAE: 0.8835
- RMSE: 1.1703
- R²: 0.4936
- Predictions within one point: 65.11%

Clipping improved the evaluation metrics slightly because it prevented predictions from going outside the valid score range.

## Task 8 – Negation

Three negative reviews containing the word "not" were tested using Model 3 and Model 5.

| Review | Model 3 | Model 5 |
|---|---:|---:|
| The breakfast was not good. | 7.0424 | 8.7034 |
| The hotel room was not clean. | 5.8549 | 8.7146 |
| The staff were not friendly and the service was not excellent. | 6.6590 | 9.9978 |

The stop-word model gave much higher predictions for these negative reviews. English stop-word removal can remove negation words such as "not". This is a problem because "not good" has a different meaning from "good". Therefore, removing stop words can sometimes damage the meaning of sentiment-related text.

## Task 9 – What the Model Learned

The most negative words included:

- rude
- dirty
- not
- terrible
- worst
- poor
- bad
- broken
- horrible

The most positive words included:

- excellent
- amazing
- perfect
- beautiful
- great
- fantastic
- best

The word "excellent" was selected for further investigation. It had a positive coefficient of approximately 3.1669. Example training reviews containing this word included "Excellent hotel friendly staff" and "Excellent location and very very comfortable".

The model learned that words such as "excellent" are generally associated with higher review scores. However, individual words do not always explain the complete meaning of a review.

## Task 10 – Error Analysis

The model's average predictions were compared with actual scores grouped by rounded score.

For low actual scores, the model often predicted higher scores. For example, a review with an actual score of 3.8 received a prediction of approximately 9.76. This is a large overestimate.

The model also underestimated some high-scoring reviews. For example, a review with an actual score of 9.6 received a prediction of approximately 4.96.

These errors show that the model sometimes struggles with unusual, short, mixed, or context-dependent reviews. TF-IDF mainly learns word patterns and may not fully understand the meaning of the entire review.

## Task 11 – New Hotel Reviews

Five new hotel reviews were tested using Model 3.

| Review | Predicted Score |
|---|---:|
| Wonderful hotel, friendly staff and clean room | 9.6905 |
| Excellent location, comfortable bed and delicious breakfast | 9.5117 |
| Dirty room, terrible bathroom and rude staff | 2.6778 |
| Noisy hotel, uncomfortable bed and poor service | 5.3878 |
| Excellent location and helpful staff, but small room and disappointing breakfast | 7.0996 |

The model gave high predictions to positive reviews and low predictions to negative reviews. The mixed review received a score between the positive and negative examples.

## Final Discussion

Ridge Regression with alpha=1 was the best model among the five tested models. After clipping predictions to the valid score range, it achieved a test MAE of approximately 0.88.

An MAE of approximately 0.9 means that the model's predictions differ from actual hotel scores by about 0.9 points on average. This is useful for estimating customer satisfaction, but the model is not perfect.

Hotels could use this type of model to help identify potentially unhappy guests by finding reviews with low predicted scores. However, predictions should not replace reading the actual reviews because the model can misunderstand negation, mixed opinions, unusual wording, and context.

Overall, this project demonstrates how text preprocessing, TF-IDF, regression models, evaluation metrics, and error analysis can be combined to predict hotel review scores.