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

# Pin an independent secondary while the stable alias continues to serve.
from concurrent.futures import ThreadPoolExecutor
assert call('/api/models/'+b+'?bits=4',b'')['ID']==b
assert {m['id'] for m in call('/v1/models')['data']}=={a,b}
def complete(model):
    return call('/v1/chat/completions',json.dumps(dict(q,model=model)).encode())['model']
with ThreadPoolExecutor(max_workers=6) as workers:
    assert list(workers.map(complete, ['forge', b, a]*6))==[a,b,a]*6
req=http.Request(url+'/api/models/'+b,method='DELETE',headers={'Authorization':'Bearer '+os.getenv('FORGE_TOKEN','')})
with http.urlopen(req,timeout=30) as f:
    assert json.load(f)['unloaded']==b
try:
    complete(b)
    raise AssertionError("unloaded model still available")
except errors.HTTPError as e:
    assert e.code==404
assert complete('forge')==a
print('concurrent version routing, unload and alias isolation verified')

# Kill only the candidate child inside the fresh disposable test container.
if os.getenv('FORGE_CHAOS_CONTAINER'):
    import subprocess
    call('/api/canary/'+b+'?bits=4',b'')
    subprocess.run(['docker','exec',os.environ['FORGE_CHAOS_CONTAINER'],'python3','-c',"""
import os,sys,signal,pathlib
expected=[b'build/forge',b'paged',('runs/registry/'+sys.argv[1]).encode()]
matches=[]
for path in pathlib.Path('/proc').glob('[0-9]*/cmdline'):
    try:
        if path.read_bytes().split(b'\\0')[:3]==expected:
            matches.append(int(path.parent.name))
    except FileNotFoundError:
        pass
assert len(matches)==1
os.kill(matches[0],signal.SIGKILL)
""",b],check=True)
    for _ in range(5):
        assert call('/v1/chat/completions',json.dumps(q).encode())['model']==a
    assert call('/api/status')['canary']['State']=='reverted'
    print('killed candidate reverted and retried on stable',flush=True)

call('/api/canary/'+b+'?bits=4',b'')
for i in range(40):
    assert call('/v1/chat/completions',json.dumps(q).encode())['model']==(b if i%5==4 else a)
status=call('/api/status')
assert status['canary']['State']=='promoted' and status['release']['ID']==b
assert call('/api/rollback',b'')['ID']==a
print('20% rollout, automatic promotion and manual reversal verified')
