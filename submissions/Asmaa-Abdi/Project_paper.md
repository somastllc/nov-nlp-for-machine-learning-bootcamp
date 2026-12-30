# Mental Health Intent Classification Using TF-IDF, Word2Vec, and Classical Machine Learning
**GitHub Repository:** [mental-health-intent-chatbot](https://github.com/Asmaa-Abdi/mental-health-intent-chatbot)

## 1. Problem Statement and Motivation

Users of mental wellness tools, reflective journals, and conversational assistants frequently express their emotional states, daily struggles, and requests for support in natural, unstructured language. Automatically identifying the user's underlying **intent**—such as `anger`, `depression`, `gratitude`, `greeting`, `loneliness`, `motivation`, `relationship`, `self_care`, or `stress`—allows a software system to respond with clearer context, more relevant guidance, and an appropriate supportive tone rather than a generic reply.

This capstone project frames **mental health intent classification** as a supervised multi-class text classification problem. Given an input message (`text`), the trained model predicts the user's emotional or conversational intent (`intent`). While an automated classifier is not a substitute for professional mental health care, crisis services, or clinical diagnosis, reliable intent detection can help organize user prompts, surface helpful coping or grounding resources, and power responsive support workflows in applications.

Who this project serves and why it matters:
* **Developers and product creators** building supportive chat interfaces, journaling tools, or wellness assistants who need fast, interpretable intent routing with low inference latency.
* **NLP learners and practitioners** comparing sparse lexical representations (such as TF-IDF with n-grams) against dense word embeddings (such as averaged Word2Vec vectors) on short, emotion-laden messages.

---


## 2. Dataset and Preprocessing

### Dataset Source, Link, and License
The project uses `dataset/cleanin_intent.json` for model training and evaluation, derived from a public mental health intent dataset.

* **Source:** Kaggle — *Intent Based Mental Health Chatbot Data*
* **Link:** https://www.kaggle.com/datasets/rishabhpancholi1302/intent-based-mental-health-chatbot-data/data
* **License:** MIT
* **Input & Target Columns:** `text` (user message text) and `intent` (target intent class label)
* **Train/Test Split:** Stratified `80/20` split (`test_size=0.2`, `random_state=7`, `stratify=y`) so every intent class is proportionally represented in both training and held-out test sets.

### Data Exploration, Cleaning, and Leakage Prevention
Before training any model, the pipeline inspects and cleans the dataset while strictly preventing data leakage between training and evaluation:
* Records missing `text` or `intent` values are removed, strings are stripped of leading and trailing whitespace, and empty strings are excluded.
* Duplicate texts are removed **before** splitting into train and test sets so the exact same text cannot appear in both training and evaluation data.
* Vectorizers (`TfidfVectorizer`) and word embeddings (`Word2Vec`) are fit **exclusively** on the training split (`X_train`) and then applied via `.transform()` or vector lookup to the test split (`X_test`).

### Preprocessing Comparison (`ngram_range`)
To evaluate a concrete preprocessing decision on the exact same train/test split, unigrams and unigrams-plus-bigrams were compared using `LogisticRegression(max_iter=1000, random_state=7)`:

* **Unigrams (`ngram_range=(1, 1)`):** Weighted F1 = `0.8532`
* **Unigrams + Bigrams (`ngram_range=(1, 2)`):** Weighted F1 = `0.8574`

Because including bigrams alongside unigrams improved weighted F1 by `+0.0042` on the same split, `ngram_range=(1, 2)` was chosen as the TF-IDF feature configuration. Negation and context-carrying words are preserved rather than aggressively removed so short emotional statements retain their phrasing.

---

## 3. Approaches

Three distinct approaches were trained and evaluated on the exact same stratified `80/20` split (`random_state=7`):

1. **TF-IDF (`ngram_range=(1, 2)`) + Multinomial Naive Bayes (`MultinomialNB`)**
   * **How it works:** Transforms text into weighted unigram and bigram TF-IDF features and applies Bayes' theorem to estimate class likelihoods under conditional feature independence assumptions.
   * **Why it was chosen:** Multinomial Naive Bayes is computationally efficient, well-suited to high-dimensional sparse text representations, and strong on short text classification.

2. **TF-IDF (`ngram_range=(1, 2)`) + Logistic Regression (`LogisticRegression`)**
   * **How it works:** Operates on the same `(1, 2)` TF-IDF feature matrix and learns linear weights per class using regularized optimization (`max_iter=1000`).
   * **Why it was chosen:** Logistic Regression provides a strong linear discriminative baseline that assigns positive or negative weights across n-gram features.

3. **Word2Vec (Average Document Vector) + Random Forest (`RandomForestClassifier`)**
   * **How it works:** Trains a `Word2Vec` model (`vector_size=100`, `window=5`, `min_count=1`, `seed=42`) solely on lowercased whitespace tokens from `X_train`, averages the 100-dimensional embeddings of known words per document (falling back to a zero vector of size 100 when no words are in vocabulary), and trains a `RandomForestClassifier` on those dense document vectors.
   * **Why it was chosen:** Evaluates whether dense semantic embeddings averaged across a message and paired with a tree ensemble outperform sparse TF-IDF n-grams on this task.

---

## 4. Results and Discussion

### Overall Comparison Table
All three approaches were evaluated on the same held-out test set using weighted summary metrics (`Accuracy`, `Precision`, `Recall`, and `F1_Weighted`):

| Approach | Accuracy | Precision (Weighted) | Recall (Weighted) | F1_Weighted |
| :--- | :---: | :---: | :---: | :---: |
| **TF-IDF + MultinomialNB** | **0.8631** | **0.8611** | **0.8631** | **0.8616** |
| **TF-IDF + LogisticRegression** | 0.8582 | 0.8608 | 0.8582 | 0.8574 |
| **Word2Vec + RandomForest** | 0.5403 | 0.5315 | 0.5403 | 0.5284 |

### Per-Class F1 Highlights
Per-class F1 scores on the test set show strong performance on high-signal intents such as `gratitude` and `greeting`, alongside lower scores on categories with overlapping emotional expressions:
* **`TF-IDF + MultinomialNB`:** Strong across categories such as `gratitude` (`1.0000`), `greeting` (`0.9888`), `relationship` (`0.9647`), `self_care` (`0.9762`), and `loneliness` (`0.9167`), with lower F1 on `anger` (`0.7727`) and `depression` (`0.6465`).
* **`TF-IDF + LogisticRegression`:** Close runner-up with `gratitude` (`1.0000`), `greeting` (`0.9880`), `relationship` (`0.9773`), and `self_care` (`0.9643`), while scoring `0.7674` on `anger` and `0.6733` on `depression`.
* **`Word2Vec + RandomForest`:** Substantially lower across classes (for example `0.3913` on `anger`, `0.2857` on `depression`, `0.4694` on `loneliness`, and `0.7959` on `gratitude`).

### Selection Rule and Best Model
* **Selection Rule:** Choose the approach with the **highest weighted F1 score** (`F1_Weighted`) on the test set so precision and recall across classes are balanced while accounting for class support.
* **Winning Model:** **`TF-IDF + MultinomialNB`** achieved the highest weighted F1 (`0.8616`) and highest accuracy (`0.8631`), outperforming `TF-IDF + LogisticRegression` (`0.8574` weighted F1, `0.8582` accuracy) and `Word2Vec + RandomForest` (`0.5284` weighted F1, `0.5403` accuracy).
* **Why TF-IDF + MultinomialNB Won:** Sparse unigram and bigram TF-IDF weights preserve exact keyword and phrase cues that distinguish intent categories, whereas averaging word vectors into a single mean vector smooths out distinct emotional signals in short texts. Only the best model and its fitted vectorizer were saved to `models/intent_bundle.joblib`.

---

## 5. Error Analysis and Examples

### Five Misclassifications from `TF-IDF + MultinomialNB`
Examining five test-set errors from `TF-IDF + MultinomialNB` highlights where intent boundaries blur:

1. **Text:** `"I feel like my emotions have shut off"` — **True Intent:** `depression` | **Predicted Intent:** `stress`
2. **Text:** `"I feel like I'm stuck in a void of isolation"` — **True Intent:** `loneliness` | **Predicted Intent:** `depression`
3. **Text:** `"I feel like I'm always on edge"` — **True Intent:** `anger` | **Predicted Intent:** `loneliness`
4. **Text:** `"I want to celebrate my small wins"` — **True Intent:** `self_care` | **Predicted Intent:** `motivation`
5. **Text:** `"I feel like my life is falling apart"` — **True Intent:** `depression` | **Predicted Intent:** `relationship`

### Error Patterns Observed
* **Short, overlapping emotional statements:** Several misclassified messages are short statements starting with `"I feel like..."` that share general emotional language across categories such as `depression`, `stress`, `loneliness`, and `anger`.
* **Adjacent intent semantics:** Categories like `self_care` and `motivation`—or `depression` and `loneliness`—can describe closely related states in brief standalone sentences without surrounding context.

### Sanity-Check Predictions on New Texts
Testing the trained model on four newly written messages not taken from the training split produced sensible intent predictions:
* Input: `"I feel completely drained today and even simple task at home feel heavy. "` -> Predicted: `stress`
* Input: `"Sometimes i sit a room full of peaple and still feel all alone."` -> Predicted: `loneliness`
* Input: `"can you give me a small step to stay focused when my motivation is low?"` -> Predicted: `motivation`
* Input: `"Hey there, thanks for listening earlier, ifeel a bit calmer now."` -> Predicted: `gratitude`

---

## 6. Limitations and Lessons Learned

* **Where the model fails:** Short, ambiguous, or emotionally nuanced sentences that share vocabulary across multiple intents (such as feeling emotionally numb, isolated, or overwhelmed) remain prone to misclassification.
* **Unseen data and scope boundaries:** The classifier operates on English text over predefined intent labels and has not been trained on multilingual code-switching, heavy slang/typos, or multi-turn dialogue history. It is a lightweight NLP classification project rather than a clinical tool.
* **Challenges and future improvements:** Maintaining a single fair train/test split, comparing preprocessing and model families consistently, and saving only the selected model bundle were key engineering lessons. Future work could explore adding more training examples for overlapping classes like `depression` and `anger`, tuning n-gram or smoothing hyperparameters on validation data, adding confidence/fallback handling for low-certainty predictions, and evaluating pretrained transformer models if additional compute is available.


