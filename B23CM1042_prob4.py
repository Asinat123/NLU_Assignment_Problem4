import pandas as pd
import sys
from newspaper import Article
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score

def scrape_articles(csv_file):
    df = pd.read_csv(csv_file)
    texts = []
    print("Scraping content from links...")
    for url in df['link']:
        try:
            article = Article(url)
            article.download()
            article.parse()
            texts.append(article.text)
        except:
            texts.append(None)
    df['text'] = texts
    return df.dropna(subset=['text'])

def main():
    # 1. Load and Scrape
    # Replace 'your_links.csv' with your actual filename
    df = scrape_articles('links.csv')
    
    X = df['text']
    y = df['label']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 2. Technique 1: Bag of Words + Naive Bayes
    bow = CountVectorizer(stop_words='english')
    X_train_bow = bow.fit_transform(X_train)
    X_test_bow = bow.transform(X_test)
    nb = MultinomialNB().fit(X_train_bow, y_train)
    
    # 3. Technique 2: TF-IDF + Logistic Regression
    tfidf = TfidfVectorizer(stop_words='english')
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)
    lr = LogisticRegression().fit(X_train_tfidf, y_train)
    
    # 4. Technique 3: N-grams (1,2) + SVM
    ngram = TfidfVectorizer(ngram_range=(1, 2), stop_words='english')
    X_train_ngram = ngram.fit_transform(X_train)
    X_test_ngram = ngram.transform(X_test)
    svm = SVC(kernel='linear').fit(X_train_ngram, y_train)

    # 5. Output Results for Report
    models = [("Naive Bayes (BoW)", nb, X_test_bow), 
              ("Logistic Regression (TF-IDF)", lr, X_test_tfidf), 
              ("SVM (N-grams)", svm, X_test_ngram)]
    
    print("\n--- Model Comparison ---")
    for name, model, X_t in models:
        y_pred = model.predict(X_t)
        print(f"\nModel: {name}")
        print(f"Accuracy: {accuracy_score(y_test, y_pred):.2f}")
        print(classification_report(y_test, y_pred))

if __name__ == "__main__":
    main()