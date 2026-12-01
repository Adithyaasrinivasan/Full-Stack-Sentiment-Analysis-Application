"""Download TweetEval sentiment splits from the original public repository."""
import csv
from pathlib import Path
from urllib.request import urlopen

BASE='https://raw.githubusercontent.com/cardiffnlp/tweeteval/main/datasets/sentiment/'
LABELS={'0':'negative','1':'neutral','2':'positive'}
ROOT=Path(__file__).resolve().parents[1]

def main():
    rows=[]
    for split in ('train','val','test'):
        with urlopen(BASE+split+'_text.txt',timeout=60) as r: texts=r.read().decode('utf-8').splitlines()
        with urlopen(BASE+split+'_labels.txt',timeout=60) as r: labels=r.read().decode('utf-8').splitlines()
        if len(texts)!=len(labels): raise ValueError('Dataset length mismatch')
        rows.extend((t,LABELS[x.strip()],split) for t,x in zip(texts,labels))
    out=ROOT/'data/tweeteval.csv'
    with out.open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f); w.writerow(['text','sentiment','split']); w.writerows(rows)
    print(f'Saved {len(rows)} rows to {out}')

if __name__=='__main__': main()
