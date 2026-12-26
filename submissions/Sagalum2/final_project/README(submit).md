# Movie Review Sentiment Analysis: Preprocessing, Model Comparison and Error Analysis

**Name:** Sagal Mohamed Yusuf

This project builds a classifier that labels IMDB movie reviews as
negative or positive. Starting from 25,000 raw reviews, I cleaned and
de-duplicated the text, split it 80/20 before fitting any vectorizer,
and compared four preprocessing choices and three models (Logistic
Regression, Naive Bayes and Linear SVM) on one fixed split. TF-IDF with
unigrams and bigrams worked best, and a Linear SVM was selected by
cross-validated macro-F1, reaching 90.2% test accuracy. The SVM and
Logistic Regression are effectively tied, and Naive Bayes is about one
point lower. Most errors come from irony, negative words used in praise,
and labels that do not match the text.

**Repository:**
https://github.com/Sagalum2/NLP-Model-Development/tree/main
