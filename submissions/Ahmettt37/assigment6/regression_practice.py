
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    root_mean_squared_error,
    r2_score
)


# ==========================================
# TASK 2: LOAD DATA AND SPLIT
# ==========================================

print("\n" + "=" * 60)
print("TASK 2: LOAD DATA AND SPLIT")
print("=" * 60)


RAW_PATH = "submissions/Ahmettt37/assigment6/clean_hotel_reviews_practice.csv"
df = pd.read_csv(RAW_PATH)

X = df["Review"]
y = df["Reviewer_Score"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=7
)

print("\nTRAINING SET")
print("Size:", len(X_train))
print("Mean score:", y_train.mean())

print("\nTEST SET")
print("Size:", len(X_test))
print("Mean score:", y_test.mean())

print("\nWHY NO STRATIFY?")
print(
    "Reviewer_Score is a continuous numerical target. "
    "Stratify is normally used to preserve class proportions "
    "in classification, not for continuous regression targets."
)


# ==========================================
# TASK 3: BASELINES
# ==========================================

print("\n" + "=" * 60)
print("TASK 3: BASELINES")
print("=" * 60)

train_mean = y_train.mean()
train_median = y_train.median()

mean_predictions = np.full(
    len(y_test), train_mean
)

median_predictions = np.full(
    len(y_test), train_median
)

mean_mae = mean_absolute_error(
    y_test, mean_predictions
)

mean_rmse = root_mean_squared_error(
    y_test, mean_predictions
)

median_mae = mean_absolute_error(
    y_test, median_predictions
)

median_rmse = root_mean_squared_error(
    y_test, median_predictions
)

print("\nMEAN BASELINE")
print("Training mean:", train_mean)
print("Test MAE:", mean_mae)
print("Test RMSE:", mean_rmse)

print("\nMEDIAN BASELINE")
print("Training median:", train_median)
print("Test MAE:", median_mae)
print("Test RMSE:", median_rmse)

if mean_mae < median_mae:
    print("\nLower MAE: MEAN BASELINE")
elif median_mae < mean_mae:
    print("\nLower MAE: MEDIAN BASELINE")
else:
    print("\nBoth baselines have equal MAE")


# ==========================================
# TASK 4: FIVE REGRESSION MODELS
# ==========================================

print("\n" + "=" * 60)
print("TASK 4: FIVE REGRESSION MODELS")
print("=" * 60)

models = {
    "Model 1 - LinearRegression": Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2
        )),
        ("regression", LinearRegression())
    ]),

    "Model 2 - Ridge alpha=0.1": Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2
        )),
        ("regression", Ridge(alpha=0.1))
    ]),

    "Model 3 - Ridge alpha=1": Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2
        )),
        ("regression", Ridge(alpha=1))
    ]),

    "Model 4 - Ridge alpha=10": Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2
        )),
        ("regression", Ridge(alpha=10))
    ]),

    "Model 5 - Ridge alpha=1 stopwords": Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            stop_words="english"
        )),
        ("regression", Ridge(alpha=1))
    ])
}

results = []
predictions = {}

for name, model in models.items():

    print("\n" + "-" * 50)
    print(name)

    model.fit(X_train, y_train)

    train_predictions = model.predict(X_train)
    test_predictions = model.predict(X_test)

    predictions[name] = test_predictions

    train_mae = mean_absolute_error(
        y_train, train_predictions
    )

    test_mae = mean_absolute_error(
        y_test, test_predictions
    )

    test_rmse = root_mean_squared_error(
        y_test, test_predictions
    )

    test_r2 = r2_score(
        y_test, test_predictions
    )

    results.append({
        "Model": name,
        "Training MAE": train_mae,
        "Test MAE": test_mae,
        "Test RMSE": test_rmse,
        "Test R2": test_r2
    })

    print("Training MAE:", train_mae)
    print("Test MAE:", test_mae)
    print("Test RMSE:", test_rmse)
    print("Test R2:", test_r2)


# ==========================================
# TASK 5: COMPARISON TABLE
# ==========================================

print("\n" + "=" * 60)
print("TASK 5: MODEL COMPARISON TABLE")
print("=" * 60)

comparison = pd.DataFrame(results)

print(comparison.to_string(index=False))

comparison["MAE Gap"] = (
    comparison["Test MAE"] -
    comparison["Training MAE"]
)

print("\nMAE GAPS")
print(
    comparison[["Model", "MAE Gap"]].to_string(
        index=False
    )
)

most_overfit = comparison.loc[
    comparison["MAE Gap"].idxmax()
]

print("\nMODEL WITH LARGEST TRAIN-TEST MAE GAP")
print(most_overfit["Model"])
print("MAE Gap:", most_overfit["MAE Gap"])


# ==========================================
# TASK 6: METRICS BY HAND
# ==========================================

print("\n" + "=" * 60)
print("TASK 6: METRICS BY HAND")
print("=" * 60)

model3 = models["Model 3 - Ridge alpha=1"]

model3_predictions = predictions[
    "Model 3 - Ridge alpha=1"
]

actual_five = y_test.iloc[:5].to_numpy()
predicted_five = model3_predictions[:5]

errors = predicted_five - actual_five
absolute_errors = np.abs(errors)
squared_errors = errors ** 2

print("\nFIRST FIVE TEST REVIEWS")

for i in range(5):

    print("\nReview", i + 1)
    print("Text:", X_test.iloc[i])
    print("Actual score:", actual_five[i])
    print("Predicted score:", predicted_five[i])
    print("Error:", errors[i])
    print("Absolute error:", absolute_errors[i])
    print("Squared error:", squared_errors[i])

manual_mae = sum(absolute_errors) / 5

manual_rmse = np.sqrt(
    sum(squared_errors) / 5
)

print("\nMANUAL MAE")
print("Sum absolute errors / 5")
print(sum(absolute_errors), "/ 5")
print(manual_mae)

print("\nMANUAL RMSE")
print("Square root of sum squared errors / 5")
print(manual_rmse)

library_mae = mean_absolute_error(
    actual_five, predicted_five
)

library_rmse = root_mean_squared_error(
    actual_five, predicted_five
)

print("\nSKLEARN MAE:", library_mae)
print("SKLEARN RMSE:", library_rmse)

print("\nCHECK MANUAL CALCULATIONS")
print("MAE matches:", np.isclose(manual_mae, library_mae))
print("RMSE matches:", np.isclose(manual_rmse, library_rmse))


# ==========================================
# TASK 7: CLIPPING PREDICTIONS
# ==========================================

print("\n" + "=" * 60)
print("TASK 7: CLIPPING PREDICTIONS")
print("=" * 60)

print("\nORIGINAL MODEL 3 PREDICTIONS")
print("Lowest:", model3_predictions.min())
print("Highest:", model3_predictions.max())

clipped_predictions = np.clip(
    model3_predictions,
    2.5,
    10
)

clipped_mae = mean_absolute_error(
    y_test, clipped_predictions
)

clipped_rmse = root_mean_squared_error(
    y_test, clipped_predictions
)

clipped_r2 = r2_score(
    y_test, clipped_predictions
)

within_one = np.mean(
    np.abs(y_test.to_numpy() - clipped_predictions) <= 1
)

print("\nCLIPPED MODEL 3")
print("MAE:", clipped_mae)
print("RMSE:", clipped_rmse)
print("R2:", clipped_r2)
print("Share within 1 point:", within_one)
print("Percentage within 1 point:", within_one * 100, "%")


# ==========================================
# TASK 8: NEGATION
# ==========================================

print("\n" + "=" * 60)
print("TASK 8: NEGATION")
print("=" * 60)

negated_reviews = [
    "The breakfast was not good.",
    "The hotel room was not clean.",
    "The staff were not friendly and the service was not excellent."
]

model5 = models["Model 5 - Ridge alpha=1 stopwords"]

for review in negated_reviews:

    prediction3 = model3.predict([review])[0]
    prediction5 = model5.predict([review])[0]

    print("\nReview:", review)
    print("Model 3 prediction:", prediction3)
    print("Model 5 prediction:", prediction5)

print("\nNEGATION EXPLANATION")
print(
    "English stop words can remove negation words such as "
    "'not'. This may change the meaning of a review because "
    "'not good' can become similar to 'good'."
)


# ==========================================
# TASK 9: WHAT THE MODEL LEARNED
# ==========================================

print("\n" + "=" * 60)
print("TASK 9: WHAT THE MODEL LEARNED")
print("=" * 60)

tfidf = model3.named_steps["tfidf"]
ridge = model3.named_steps["regression"]

feature_names = tfidf.get_feature_names_out()
weights = ridge.coef_

weight_table = pd.DataFrame({
    "Word": feature_names,
    "Weight": weights
})

negative_words = weight_table.sort_values(
    "Weight", ascending=True
).head(10)

positive_words = weight_table.sort_values(
    "Weight", ascending=False
).head(10)

print("\n10 MOST NEGATIVE WORD WEIGHTS")
print(negative_words.to_string(index=False))

print("\n10 MOST POSITIVE WORD WEIGHTS")
print(positive_words.to_string(index=False))


# Find a surprising positive unigram with training examples
surprising_words = weight_table[
    ~weight_table["Word"].str.contains(" ")
].sort_values("Weight", ascending=False)

selected_word = None
selected_examples = None

for word in surprising_words["Word"]:

    matching = X_train[
        X_train.str.contains(
            rf"\b{word}\b",
            case=False,
            regex=True,
            na=False
        )
    ]

    if len(matching) >= 3:
        selected_word = word
        selected_examples = matching.head(3)
        break

print("\nSURPRISING WORD")
print("Selected word:", selected_word)

if selected_word is not None:

    selected_weight = weight_table.loc[
        weight_table["Word"] == selected_word,
        "Weight"
    ].iloc[0]

    print("Weight:", selected_weight)

    print("\nTHREE TRAINING REVIEWS CONTAINING THIS WORD")

    for review in selected_examples:
        print("-", review)

else:
    print("No suitable word with three examples was found.")


# ==========================================
# TASK 10: ERROR ANALYSIS
# ==========================================

print("\n" + "=" * 60)
print("TASK 10: ERROR ANALYSIS")
print("=" * 60)

error_df = pd.DataFrame({
    "Review": X_test.to_numpy(),
    "Actual": y_test.to_numpy(),
    "Prediction": clipped_predictions
})

error_df["Rounded Score"] = error_df["Actual"].round()

error_df["Error"] = (
    error_df["Prediction"] - error_df["Actual"]
)

print("\nAVERAGE PREDICTION FOR EACH TRUE SCORE BAND")

band_results = error_df.groupby(
    "Rounded Score"
)["Prediction"].mean()

print(band_results.to_string())

print("\n5 BIGGEST OVERESTIMATES")

overestimates = error_df.sort_values(
    "Error", ascending=False
).head(5)

print(
    overestimates[
        ["Review", "Actual", "Prediction", "Error"]
    ].to_string(index=False)
)

print("\n5 BIGGEST UNDERESTIMATES")

underestimates = error_df.sort_values(
    "Error", ascending=True
).head(5)

print(
    underestimates[
        ["Review", "Actual", "Prediction", "Error"]
    ].to_string(index=False)
)


# ==========================================
# TASK 11: NEW REVIEWS
# ==========================================

print("\n" + "=" * 60)
print("TASK 11: NEW HOTEL REVIEWS")
print("=" * 60)

new_reviews = [
    "The hotel was wonderful, the staff were friendly and the room was very clean.",
    "Excellent location, comfortable bed and delicious breakfast.",
    "The room was dirty, the bathroom was terrible and the staff were rude.",
    "The hotel was noisy, the bed was uncomfortable and the service was poor.",
    "The location was excellent and the staff were helpful, but the room was small and breakfast was disappointing."
]

new_predictions = model3.predict(new_reviews)

new_clipped = np.clip(
    new_predictions,
    2.5,
    10
)

for i in range(len(new_reviews)):

    print("\nNew review", i + 1)
    print("Text:", new_reviews[i])
    print("Original prediction:", new_predictions[i])
    print("Clipped prediction:", new_clipped[i])


# ==========================================
# FINISHED
# ==========================================

print("\n" + "=" * 60)
print("ALL TASKS COMPLETED")
print("=" * 60)
