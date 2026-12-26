

import pandas as pd


RAW_PATH = "submissions/Ahmettt37/assigment6/hotel_reviews.csv"
df = pd.read_csv(RAW_PATH)





# ==========================================
# TASK 1: EXPLORE HOTEL REVIEWS
# ==========================================

print("\n" + "=" * 60)
print("TASK 1: EXPLORE HOTEL REVIEWS")
print("=" * 60)



print("\nFIRST FIVE ROWS")
print(df.head())

print("\nDATASET SHAPE")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

print("\nMISSING VALUES")
print(df.isnull().sum())

print("\nNO NEGATIVE PLACEHOLDERS")
print((df["Negative_Review"] == "No Negative").sum())

print("\nNO POSITIVE PLACEHOLDERS")
print((df["Positive_Review"] == "No Positive").sum())

print("\nREVIEWER SCORE SUMMARY")
print(df["Reviewer_Score"].describe())

print("\nDIFFERENT SCORE VALUES")
print(df["Reviewer_Score"].nunique())

print("\nMEAN REVIEWER SCORE")
print(df["Reviewer_Score"].mean())


# ==========================================
# TASK 2: CLEAN HOTEL REVIEWS
# ==========================================

print("\n" + "=" * 60)
print("TASK 2: CLEAN HOTEL REVIEWS")
print("=" * 60)

clean_df = df.copy()

# Remove placeholders
clean_df["Negative_Review"] = clean_df["Negative_Review"].replace(
    "No Negative", ""
)

clean_df["Positive_Review"] = clean_df["Positive_Review"].replace(
    "No Positive", ""
)

print("\nAFTER REMOVING PLACEHOLDERS")
print("Rows:", len(clean_df))

# Join positive and negative reviews
clean_df["Review"] = (
    clean_df["Positive_Review"].fillna("") + " " +
    clean_df["Negative_Review"].fillna("")
)

print("\nAFTER JOINING REVIEWS")
print("Rows:", len(clean_df))

# Normalize whitespace
clean_df["Review"] = clean_df["Review"].str.replace(
    r"\s+", " ", regex=True
).str.strip()

print("\nAFTER NORMALIZING WHITESPACE")
print("Rows:", len(clean_df))

# Remove empty reviews
clean_df = clean_df[clean_df["Review"] != ""].copy()

print("\nAFTER REMOVING EMPTY REVIEWS")
print("Rows:", len(clean_df))

# Remove duplicate reviews
clean_df = clean_df.drop_duplicates(subset=["Review"]).copy()

print("\nAFTER REMOVING DUPLICATES")
print("Rows:", len(clean_df))

# Save cleaned dataset

OUTPUT_PATH = "submissions/Ahmettt37/assigment6/clean_hotel_reviews_practice.csv"

clean_df.to_csv(OUTPUT_PATH, index=False)

print("\nCLEANED DATASET SAVED")
print("File:", OUTPUT_PATH)

print("\nFIRST FIVE CLEANED REVIEWS")
print(clean_df[["Review", "Reviewer_Score"]].head())


