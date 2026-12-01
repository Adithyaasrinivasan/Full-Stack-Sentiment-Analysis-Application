"""Train and evaluate a three-class sentiment classifier from a labeled CSV."""
import argparse
import json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.dummy import DummyClassifier
from ml.text import clean_text

ROOT = Path(__file__).resolve().parents[1]
LABELS = ['negative', 'neutral', 'positive']


def train(csv_path, output):
    df = pd.read_csv(csv_path).dropna(subset=['text', 'sentiment'])
    df['sentiment'] = df.sentiment.astype(str).str.strip().str.lower()
    df['text'] = df.text.astype(str).map(clean_text)
    df = df[df.sentiment.isin(LABELS) & df.text.ne('')]
    # Remove ambiguous duplicates entirely, then deduplicate before splitting.
    df = df[df.groupby('text').sentiment.transform('nunique').eq(1)]
    if 'split' in df.columns:
        # Prioritise official test examples when duplicates span splits.
        df = df.assign(priority=df['split'].map({'test':0,'train':1,'val':2})).sort_values('priority')
    df = df.drop_duplicates('text')
    if set(df.sentiment) != set(LABELS) or df.sentiment.value_counts().min() < 5:
        raise ValueError('Need at least five unique examples per sentiment class.')
    if 'split' in df.columns:
        tr = df[df['split'].isin(['train','val'])]; te = df[df['split'].eq('test')]
        X_train, y_train, X_test, y_test = tr.text, tr.sentiment, te.text, te.sentiment
    else:
        X_train, X_test, y_train, y_test = train_test_split(df.text, df.sentiment, test_size=0.25, random_state=42, stratify=df.sentiment)
    model = Pipeline([('features', FeatureUnion([
        ('words', TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True, max_features=40000)),
        ('chars', TfidfVectorizer(analyzer='char', ngram_range=(3,5), sublinear_tf=True, max_features=50000))])),
        ('classifier', LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42))])
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    baseline = DummyClassifier(strategy='most_frequent').fit(X_train, y_train)
    report = {'dataset': Path(csv_path).name, 'train_size': len(X_train), 'test_size': len(X_test), 'accuracy': accuracy_score(y_test,pred), 'baseline_accuracy': baseline.score(X_test,y_test), 'labels': LABELS, 'classification_report': classification_report(y_test,pred,labels=LABELS,output_dict=True,zero_division=0), 'confusion_matrix': confusion_matrix(y_test,pred,labels=LABELS).tolist()}
    output = Path(output); output.mkdir(parents=True,exist_ok=True)
    joblib.dump(model,output/'sentiment.joblib')
    (output/'metrics.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
    return report

if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('--data',default=str(ROOT/'data/demo.csv')); p.add_argument('--output',default=str(ROOT/'models')); a=p.parse_args(); train(a.data,a.output)
