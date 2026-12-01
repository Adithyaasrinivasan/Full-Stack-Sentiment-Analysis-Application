from pathlib import Path
from collections import Counter
from functools import lru_cache
import csv
import json
import os
import joblib
from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from ml.text import clean_text

ROOT=Path(__file__).resolve().parents[1]
MODEL_DIR=Path(os.getenv('MODEL_DIR', str(ROOT/'models')))
DATA_PATH=Path(os.getenv('SEARCH_DATA', str(ROOT/'data/tweeteval.csv' if (ROOT/'data/tweeteval.csv').exists() else ROOT/'data/demo.csv')))
app=FastAPI(title='Sentiment Dashboard API',version='1.0.0')

class Single(BaseModel):
    text: str=Field(min_length=1,max_length=5000)

class Batch(BaseModel):
    texts: list[str]=Field(min_length=1,max_length=200)

@lru_cache(maxsize=1)
def get_model():
    path=MODEL_DIR/'sentiment.joblib'
    if not path.exists(): raise HTTPException(503,'Train the model first: python -m ml.train')
    return joblib.load(path)

def predict(texts):
    if any(not t.strip() or len(t)>5000 for t in texts): raise HTTPException(422,'Each text must contain 1–5000 characters.')
    model=get_model(); probs=model.predict_proba([clean_text(t) for t in texts]); classes=model.classes_
    results=[]
    for t,p in zip(texts,probs):
        idx=int(p.argmax()); results.append({'text':t,'sentiment':str(classes[idx]),'confidence':float(p[idx]),'probabilities':{str(c):float(v) for c,v in zip(classes,p)}})
    counts=Counter(r['sentiment'] for r in results)
    return {'total':len(results),'counts':{k:counts[k] for k in ('positive','neutral','negative')},'results':results}

@app.get('/api/health')
def health(): return {'status':'ok','model_ready':(MODEL_DIR/'sentiment.joblib').exists()}

@app.get('/api/metrics')
def metrics():
    p=MODEL_DIR/'metrics.json'
    if not p.exists(): raise HTTPException(404,'No training metrics available')
    return json.loads(p.read_text())

@app.post('/api/predict')
def single(body:Single): return predict([body.text])['results'][0]

@app.post('/api/batch')
def batch(body:Batch): return predict(body.texts)

@app.get('/api/search')
def search(q:str=Query(min_length=1,max_length=100),limit:int=Query(100,ge=1,le=200)):
    if not q.strip(): raise HTTPException(422,'Enter a keyword')
    if not DATA_PATH.exists(): raise HTTPException(503,'Search dataset not found')
    texts=[]
    with DATA_PATH.open(encoding='utf-8',newline='') as f:
        for row in csv.DictReader(f):
            t=row.get('text','')
            if q.strip().casefold() in t.casefold() and 0<len(t)<=5000:
                texts.append(t)
                if len(texts)>=limit: break
    result=predict(texts) if texts else {'total':0,'counts':{'positive':0,'neutral':0,'negative':0},'results':[]}
    result['source']=DATA_PATH.name; return result

app.mount('/',StaticFiles(directory=ROOT/'app/static',html=True),name='dashboard')
