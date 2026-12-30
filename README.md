# Restaurant Review Sentiment Analysis

A Machine Learning project that classifies restaurant reviews as positive or negative using Naive Bayes algorithms.

## Techniques Used
- Text preprocessing and stemming
- Bag of Words
- TF-IDF
- Binary feature extraction
- Multinomial Naive Bayes
- Bernoulli Naive Bayes

## Model Performance

| Model | Accuracy |
|---|---:|
| MultinomialNB + BoW | 81.91% |
| MultinomialNB + TF-IDF | 79.40% |
| BernoulliNB + Binary | 83.42% |

**Best Model:** Bernoulli Naive Bayes

## Technologies Used
Python, Pandas, NumPy, NLTK, Scikit-learn, Matplotlib, Seaborn, Pickle and Streamlit.

## Run the Application

```bash
pip install -r requirements.txt
streamlit run app.py
```
