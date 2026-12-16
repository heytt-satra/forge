"""Namespace-scoped TrainingJob controller with deterministic reconciliation."""
import json, logging, os, pathlib, re, ssl, time
from urllib.request import Request, urlopen
from urllib.error import HTTPError

SA = pathlib.Path('/var/run/secrets/kubernetes.io/serviceaccount')
NAMES = {31328:('tiny',64),12835200:('small',2048),126352128:('large',4096)}
SECURITY = dict(allowPrivilegeEscalation=False,readOnlyRootFilesystem=True,
                capabilities={'drop':['ALL']})

def render(resource, image):
    meta,s = resource['metadata'],resource['spec']
    t,m,g,d = s['training'],s['model'],s['resources'],s['dataset']
    if m['precision'] not in ('fp32','fp16','bf16') or g['gpus']!=1 or m['parameters'] not in NAMES:
        raise ValueError('unsupported shape, precision or GPU count')
    name,mb = NAMES[m['parameters']]
    source = re.fullmatch(r'pvc://forge-datasets/([A-Za-z0-9][A-Za-z0-9_.-]{0,127})',d['uri'])
    if not source or not re.fullmatch('[a-f0-9]{64}', d['sha256']):
        raise ValueError('dataset must be a pinned file on forge-datasets')
    owner = dict(apiVersion='forge.ai/v1alpha1',kind='TrainingJob',name=meta['name'],
                 uid=meta['uid'],controller=True)
    uid=meta['uid']
    args=['--source','/datasets/'+source[1],'--digest',d['sha256'],'--output','/app/runs/jobs/'+uid,
          '--model',name,'--steps',str(t['steps']),'--batch',str(t['batchSize']),
          '--rate',str(t['learningRate']),'--interval',str(t['checkpointInterval'])]
    container = dict(name='train',image=image,imagePullPolicy='IfNotPresent',
        command=['python3','infrastructure/operator/run.py'],args=args,
        securityContext=SECURITY,env=[{'name':'FORGE_MB','value':str(mb)},
            {'name':'FORGE_PRECISION','value':m['precision']},
            {'name':'FORGE_RECOMPUTE','value':'1'}],
        resources={'limits':{'nvidia.com/gpu':1,'memory':g['memory'],'cpu':'4'},
                   'requests':{'nvidia.com/gpu':1,'memory':g['memory'],'cpu':'1'}},
        volumeMounts=[dict(name='data',mountPath='/datasets',readOnly=True),
                      dict(name='output',mountPath='/app/runs')])
    pod = dict(automountServiceAccountToken=False,restartPolicy='Never',
        securityContext=dict(runAsNonRoot=True,runAsUser=10001,fsGroup=10001,
                             seccompProfile={'type':'RuntimeDefault'}),
        containers=[container],volumes=[
            dict(name='data',persistentVolumeClaim=dict(claimName='forge-datasets',readOnly=True)),
            dict(name='output',persistentVolumeClaim=dict(claimName='forge-checkpoints'))])
    return dict(apiVersion='batch/v1',kind='Job',
        metadata=dict(name='forge-'+uid,ownerReferences=[owner]),
        spec=dict(backoffLimit=2,template=dict(spec=pod)))

class Client:
    def __init__(self, endpoint='https://kubernetes.default.svc'):
        self.endpoint=endpoint
        self.ctx=ssl.create_default_context(cafile=str(SA/'ca.crt'))
        ns=(SA/'namespace').read_text().strip()
        self.resources='/apis/forge.ai/v1alpha1/namespaces/'+ns+'/trainingjobs'
        self.jobs='/apis/batch/v1/namespaces/'+ns+'/jobs'

    def request(self, path, method='GET', data=None):
        content_type='application/merge-patch+json' if method=='PATCH' else 'application/json'
        req=Request(self.endpoint+path,method=method,
            data=None if data is None else json.dumps(data).encode(),
            headers={'Authorization':'Bearer '+(SA/'token').read_text().strip(),'Content-Type':content_type})
        with urlopen(req,context=self.ctx,timeout=10) as response:
            return json.load(response)

def reconcile(api, cr, image):
    meta=cr['metadata']
    if meta.get('deletionTimestamp'):
        return
    job=render(cr,image)
    name=job['metadata']['name']
    try:
        current=api.request(api.jobs+'/'+name)
    except HTTPError as e:
        if e.code!=404:
            raise
        current=api.request(api.jobs,'POST',job)
    owners=current['metadata'].get('ownerReferences',[])
    if not any(o.get('uid')==meta['uid'] and o.get('controller') for o in owners):
        raise ValueError('ownership mismatch')
    s=current.get('status',{})
    phase='Running' if s.get('active') else 'Pending'
    for item in s.get('conditions',[]):
        if item.get('status')=='True' and item.get('type') in ('Failed','Complete'):
            phase=item['type']
    status=dict(phase=phase,jobName=name,observedGeneration=meta['generation'])
    if status!=cr.get('status'):
        api.request(api.resources+'/'+meta['name']+'/status','PATCH',
                    {'metadata':{'resourceVersion':meta['resourceVersion']},'status':status})

if __name__=='__main__':
    api=Client()
    image=os.environ['FORGE_IMAGE']
    while True:
        try:
            for obj in api.request(api.resources)['items']:
                try:
                    reconcile(api,obj,image)
                except Exception:
                    logging.exception('failed to reconcile %s',obj['metadata']['name'])
        except Exception:
            logging.exception('list failed')
        time.sleep(5)
