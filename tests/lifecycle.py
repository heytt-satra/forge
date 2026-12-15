"""Run against a disposable local gateway. Leaves two example versions."""
import json, os, time, urllib.request as http, urllib.error as errors
from pathlib import Path

url = os.getenv("FORGE_URL","http://127.0.0.1:8787")
def call(path, body=None, raw=False):
    req=http.Request(url+path,body,headers={"Authorization":"Bearer "+os.getenv("FORGE_TOKEN","")})
    with http.urlopen(req,timeout=60) as f:
        return f.read() if raw else json.load(f)

def train(data):
    job=call('/api/jobs',data)
    for _ in range(120):
        current=next(j for j in call('/api/status')['jobs'] if j['ID']==job['ID'])
        if current['Status']=='ready':
            assert current['History'][-1]['step']==200
            return current['ID']
        if current['Status']=='failed':
            raise RuntimeError(current['Error'])
        time.sleep(1)
    raise TimeoutError()

sample=Path('training/corpus.txt').read_bytes()
a=train(sample)
print('first',call('/api/deploy/'+a+'?bits=8',b''),flush=True)
q=dict(model='forge',messages=[dict(role='user',content='int ')],max_tokens=10)
response=call('/v1/chat/completions',json.dumps(q).encode())
assert response['usage']['completion_tokens']==10
stream=call('/v1/chat/completions',json.dumps(dict(q,stream=True)).encode(),True).decode()
assert stream.endswith('data: [DONE]\n\n')
chunks=[json.loads(x[6:])['choices'][0]['delta'].get('content','') for x in stream.splitlines() if x.startswith('data: {')]
assert ''.join(chunks)==response['choices'][0]['message']['content']
b=train(sample+b'\nint min(int a, int b) { return a < b ? a : b; }\n')
print('second',call('/api/deploy/'+b+'?bits=4',b''),flush=True)
try:
    call('/api/deploy/unregistered',b'')
    raise AssertionError('invalid release accepted')
except errors.HTTPError as e:
    assert e.code==422
assert call('/api/status')['release']['ID']==b
assert call('/api/rollback',b'')['ID']==a
assert b'forge_tokens_total' in call('/metrics',raw=True)
print('stream matched, failed deployment isolated, rollback verified')
