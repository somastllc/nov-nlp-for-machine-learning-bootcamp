# Language Detection System

> Somali, English, and Arabic Language Detection Using Machine Learning And NLP

### 1. Introduction

Language is an essential means of communication that allows people to exchange information, ideas, and knowledge. With the rapid growth of digital communication, social media, websites, and online platforms, people use different languages to communicate every day. However, identifying the language of a text manually can be difficult and time-consuming, especially when dealing with large amounts of multilingual information.

Machine Learning (ML) provides an effective solution by automatically identifying the language of a given text through analyzing words, characters, and linguistic patterns. This project aims to develop a **Language Detection System** using supervised machine learning algorithms. The system will analyze user-provided text and classify it into one of three languages: Somali, English, or Arabic.

The final model will be integrated into a simple web application where users can enter or paste text and receive an instant prediction showing the detected language. The system will also demonstrate how Natural Language Processing (NLP) and Machine Learning can be applied to multilingual text classification.

### 2. Problem Statement

With the increasing use of multilingual communication on digital platforms, identifying the language of written text has become an important task. Manually detecting languages can be difficult, particularly when handling large amounts of text or languages with different writing systems.

There is a need for an automated and reliable language detection system that can identify whether a given text is written in Somali, English, or Arabic. Therefore, this project aims to develop a machine learning-based solution that automatically detects and classifies these three languages accurately and efficiently.

### 3. Objectives

#### General Objective

To develop a machine learning-based language detection system capable of automatically identifying and classifying text into Somali, English, and Arabic languages.

#### Specific Objectives

- To collect and prepare a multilingual text dataset containing Somali, English, and Arabic sentences.
- To preprocess and clean the text data for machine learning.
- To apply Natural Language Processing (NLP) techniques for text representation and feature extraction.
- To train and evaluate multiple machine learning classification algorithms.
- To compare the performance of Naive Bayes, Logistic Regression, and Support Vector Machine (SVM).
- To evaluate the models using Accuracy, Precision, Recall, and F1-score.
- To develop a web-based application that detects the language of user-provided text.
- To save and integrate the best-performing trained model into the web application.

### 4. Dataset

The project will use a multilingual text dataset containing samples from three languages: **Somali, English, and Arabic**.

The dataset will contain different sentences, words, and paragraphs written in each language. Each text sample will have a corresponding language label indicating whether it belongs to Somali, English, or Arabic.

The dataset will include two main columns:

| Column | Description |
|---|---|
| Text | A sentence or paragraph written in a specific language. |
| Language | The corresponding language label: Somali, English, or Arabic. |

Example dataset:

| Text | Language |
|---|---|
| Waxaan bartaa cilmiga kombiyuutarka. | Somali |
| I am learning computer science. | English |
| أنا أتعلم علوم الكمبيوتر. | Arabic |
| Sidee tahay maanta? | Somali |
| How are you today? | English |
| كيف حالك اليوم؟ | Arabic |

The dataset will be divided into training and testing sets to train the machine learning models and evaluate their performance on unseen text.

### 5. Methodology

The project will follow these steps:

1. **Data Collection:** Collect text samples from Somali, English, and Arabic sources to create a multilingual dataset.

2. **Data Inspection:** Examine the dataset to identify missing values, duplicate sentences, and incorrect language labels.

3. **Data Preprocessing:** Clean the text data by removing unnecessary spaces, handling missing values, and preparing the text for analysis. Arabic and Somali characters will be preserved correctly.

4. **Exploratory Data Analysis (EDA):** Analyze the distribution of the three languages and visualize the number of text samples belonging to each language.

5. **Feature Extraction:** Apply TF-IDF (Term Frequency-Inverse Document Frequency) and character-level N-grams to convert text into numerical features that machine learning algorithms can understand.

6. **Data Splitting:** Divide the dataset into training and testing sets.

7. **Model Training:** Train and compare the following machine learning classification algorithms:
   - Multinomial Naive Bayes
   - Logistic Regression
   - Support Vector Machine (SVM)

8. **Model Evaluation:** Evaluate the trained models using:
   - Accuracy
   - Precision
   - Recall
   - F1-score
   - Confusion Matrix

9. **Model Selection:** Compare the results and select the best-performing model based on its evaluation metrics.

10. **Model Deployment:** Save the selected trained model using Joblib and integrate it into a web application using Streamlit.

11. **System Testing:** Test the application using different Somali, English, and Arabic sentences to verify its language detection performance.

### 6. Expected Outcomes

The project is expected to produce an intelligent language detection system capable of automatically identifying whether a given text is written in Somali, English, or Arabic.

The developed web application will allow users to enter or paste text and receive an instant language prediction. The system is expected to demonstrate the practical application of Natural Language Processing and Machine Learning in multilingual communication.

Additionally, the project will provide an opportunity to explore Somali language technology and demonstrate how artificial intelligence can support the development of language-based digital solutions.

### 7. Tools and Technologies

The following tools and technologies will be used to develop the project:

- **Python:** Main programming language.
- **Pandas:** Dataset loading, exploration, and preprocessing.
- **NumPy:** Numerical operations.
- **Scikit-learn:** Machine learning model development and evaluation.
- **TF-IDF Vectorizer:** Text feature extraction.
- **N-grams:** Character and word pattern extraction.
- **NLTK:** Natural Language Processing tasks where necessary.
- **Matplotlib:** Data visualization.
- **Streamlit:** Web application development.
- **Joblib:** Saving and loading the trained machine learning model.
- **Visual Studio Code:** Development environment.

### 8. Conclusion

This project demonstrates how Machine Learning and Natural Language Processing can be used to develop an automated language detection system. By applying different classification algorithms, the system will identify and classify text into Somali, English, and Arabic languages.

Through dataset preparation, text preprocessing, feature extraction, model training, and evaluation, the project aims to develop an accurate and efficient language detection solution. Integrating the best-performing model into a user-friendly web application will make the system accessible to users who need to identify languages quickly.

Furthermore, this project highlights the importance of developing language technologies that support Somali alongside widely used international languages such as English and Arabic. It also demonstrates the potential of artificial intelligence in improving multilingual communication and supporting digital innovation.