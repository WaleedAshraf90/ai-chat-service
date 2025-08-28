import sys, os; sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import os
import asyncio
from fastapi.testclient import TestClient
from app.main import app

os.environ['PROVIDER'] = 'local'

client = TestClient(app)

def test_health():
    r = client.get('/api/health')
    assert r.status_code == 200
    data = r.json()
    assert data['status'] == 'ok'

def test_chat_local():
    payload = {'session_id': 'test', 'message': 'Hello there'}
    r = client.post('/api/chat', json=payload)
    assert r.status_code == 200
    data = r.json()
    assert 'reply' in data
    assert data['session_id'] == 'test'
