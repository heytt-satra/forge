"""Closed-loop latency samples for the loopback completion API."""
import argparse, concurrent.futures, json, math, os, time
from urllib.request import Request, urlopen

def request(path,body=None):
    base=os.environ.get('FORGE_URL','http://127.0.0.1:8787')
    req=Request(base+path,body,headers={'Authorization':'Bearer '+os.getenv('FORGE_TOKEN','')})
    with urlopen(req,timeout=45) as f:
        return json.load(f)

def one(i):
    prompts=['int ', 'return ', 'for (', 'float ', 'if (']
    body=dict(model='forge',messages=[dict(role='user',content=prompts[i%len(prompts)])],max_tokens=8)
    start=time.perf_counter()
    response=request('/v1/chat/completions',json.dumps(body).encode())
    elapsed=time.perf_counter()-start
    assert response['usage']['completion_tokens']==8
    return elapsed*1000,response['model']

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--candidate',help='start an INT8 canary and verify promotion before timing')
    parser.add_argument('--clients',type=int,default=4,choices=range(1,9))
    parser.add_argument('--requests',type=int,default=100)
    args=parser.parse_args()
    if args.candidate:
        request('/api/canary/'+args.candidate+'?bits=8',b'')
        for i in range(40):
            one(i)
        status=request('/api/status')
        assert status['canary']['State']=='promoted' and status['release']['ID']==args.candidate
    release=request('/api/status')['release']
    for i in range(5):
        one(i)
    start=time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(args.clients) as pool:
        samples=list(pool.map(one, range(args.requests)))
    elapsed=time.perf_counter()-start
    assert all(model==release['ID'] for _,model in samples)
    ordered=sorted(ms for ms,_ in samples)
    result=dict(preset=release['Preset'],bits=release['Bits'],clients=args.clients,
                requests=len(samples),tokens_per_request=8,wall_s=elapsed,
                generated_tokens_s=len(samples)*8/elapsed,
                percentiles_ms={p:ordered[math.ceil(p*len(samples)/100)-1] for p in [50,95,99]},
                latency_ms=[round(ms,4) for ms,_ in samples])
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    main()
