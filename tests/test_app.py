from fastapi.testclient import TestClient
from app import main
from ml.train import train, ROOT
from ml.text import clean_text
import pytest

@pytest.fixture(scope='module',autouse=True)
def model(tmp_path_factory):
    path=tmp_path_factory.mktemp('model'); train(ROOT/'data/demo.csv',path); main.MODEL_DIR=path; main.get_model.cache_clear(); yield; main.get_model.cache_clear()

client=TestClient(main.app)

def test_clean(): assert clean_text('HELLO @alice #News https://example.com')=='hello USER news URL'
def test_home(): assert client.get('/').status_code==200
def test_health(): assert client.get('/api/health').json()['model_ready']
def test_single():
    r=client.post('/api/predict',json={'text':'I love this'}); assert r.status_code==200; d=r.json(); assert d['sentiment'] in ['positive','negative','neutral']; assert abs(sum(d['probabilities'].values())-1)<1e-6

def test_batch():
    d=client.post('/api/batch',json={'texts':['good','bad','today']}).json(); assert d['total']==3; assert sum(d['counts'].values())==3

def test_invalid(): assert client.post('/api/batch',json={'texts':[' ']}).status_code==422

def test_search(): assert client.get('/api/search?q=update').json()['total']>0

def test_empty_search(): assert client.get('/api/search?q=zzzxxyy').json()['total']==0

def test_metrics(): assert client.get('/api/metrics').json()['test_size']==15
