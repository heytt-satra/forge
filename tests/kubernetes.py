"""Real ephemeral etcd + kube-apiserver test, isolated from any user context.

Requires KUBEBUILDER_ASSETS (envtest kube-apiserver, etcd, kubectl), Helm,
OpenSSL, PyYAML. No cluster, cloud account, container runtime or root required.
"""
import json, os, secrets, socket, subprocess as sp, sys, tempfile, time
from contextlib import contextmanager, ExitStack
from pathlib import Path
from urllib.error import HTTPError
import yaml

sys.path.insert(0,'infrastructure/operator')
import controller
assets=Path(os.environ['KUBEBUILDER_ASSETS']).resolve()

def endpoint(scheme):
    with socket.socket() as s:
        s.bind(('127.0.0.1',0))
        return f'{scheme}://127.0.0.1:{s.getsockname()[1]}'

@contextmanager
def daemon(root, name, *args):
    log=root/(name+'.log')
    with log.open('w') as sink:
        child=sp.Popen([assets/name,*args],stdout=sink,stderr=sp.STDOUT)
        try:
            yield child
        finally:
            if child.poll() is not None and child.returncode:
                print(log.read_text()[-1500:],file=sys.stderr)
            child.terminate()
            try:
                child.wait(timeout=10)
            except sp.TimeoutExpired:
                child.kill()
                child.wait()

def exercise():
    with tempfile.TemporaryDirectory() as tmp,ExitStack() as stack:
        d=Path(tmp)
        def run(*args, **kw):
            return sp.run(args,check=True,text=True,stdout=sp.PIPE,**kw).stdout
        peer=endpoint('http')
        db=endpoint('http')
        api=endpoint('https')
        stack.enter_context(daemon(d,'etcd','--data-dir='+tmp+'/data','--listen-client-urls='+db,
            '--advertise-client-urls='+db,'--listen-peer-urls='+peer,'--initial-advertise-peer-urls='+peer,
            '--initial-cluster=default='+peer))
        key=tmp+'/tls.key'
        cert=tmp+'/ca.crt'
        run('openssl','req','-x509','-nodes','-newkey','rsa:2048','-days','1','-subj','/CN=localhost',
            '-addext','subjectAltName=IP:127.0.0.1','-keyout',key,'-out',cert,stderr=sp.DEVNULL)
        token=secrets.token_hex(32)
        (d/'auth.csv').write_text(token+',test-admin,local-admin,system:masters\n')
        server=stack.enter_context(daemon(d,'kube-apiserver','--etcd-servers='+db,
            '--bind-address=127.0.0.1','--advertise-address=127.0.0.1',
            '--secure-port='+api.split(':')[-1],'--service-cluster-ip-range=10.88.0.0/24',
            '--tls-cert-file='+cert,'--tls-private-key-file='+key,'--service-account-key-file='+key,
            '--service-account-signing-key-file='+key,'--service-account-issuer='+api,
            '--token-auth-file='+tmp+'/auth.csv','--authorization-mode=RBAC','--anonymous-auth=false'))
        config=d/'config'
        config.write_text(json.dumps(dict(apiVersion='v1',kind='Config',clusters=[dict(name='test',
            cluster={'server':api,'certificate-authority':cert})],users=[dict(name='admin',user=dict(token=token))],
            contexts=[dict(name='test',context=dict(cluster='test',user='admin',namespace='forge'))],
            **{'current-context':'test'})))
        def kube(*args,**kw):
            return run(assets/'kubectl','--kubeconfig',config,'--request-timeout=5s',*args,**kw)
        for _ in range(60):
            if server.poll() is not None: raise RuntimeError('API failed to start')
            try:
                if kube('get','--raw=/readyz',stderr=sp.DEVNULL).strip()=='ok':break
            except sp.CalledProcessError:
                pass
            time.sleep(.5)
        else: raise TimeoutError('API startup')
        kube('create','namespace','forge')
        kube('apply','-f','infrastructure/helm/forge/crds/trainingjobs.yaml')
        kube('wait','--for=condition=Established','crd/trainingjobs.forge.ai','--timeout=20s')
        manifest=run('helm','template','forge','infrastructure/helm/forge','--namespace','forge')
        kube('apply','-f','-',input=manifest)
        kube('apply','-f','infrastructure/kubernetes/example.yaml')
        (d/'namespace').write_text('forge')
        (d/'token').write_text(kube('create','token','forge-controller').strip())
        controller.SA=d
        client=controller.Client(endpoint=api)
        try:
            client.request('/api/v1/namespaces/forge/secrets')
            raise AssertionError('unexpected privileges')
        except HTTPError as e:
            assert e.code==403,e
        for _ in range(2):
            cr=client.request(client.resources)['items'][0]
            controller.reconcile(client,cr,'forge:local')
        jobs=json.loads(kube('get','jobs','-o','json'))['items']
        assert len(jobs)==1
        job=jobs[0]
        pod=job['spec']['template']['spec']
        assert pod['containers'][0]['resources']['limits']['nvidia.com/gpu']=='1'
        assert pod['automountServiceAccountToken'] is False
        assert job['metadata']['ownerReferences'][0]['uid']==cr['metadata']['uid']
        assert cr['status']['phase']=='Pending'
        if os.getenv('FORGE_CAPTURE_JOB')=='1':
            Path('build').mkdir(exist_ok=True)
            Path('build/job.json').write_text(json.dumps(pod['containers'][0]))
        try:
            kube('patch','ftj','tiny-code','--type=merge','-p','{"spec":{"training":{"steps":8}}}',stderr=sp.PIPE)
            raise AssertionError('mutable spec')
        except sp.CalledProcessError as e:
            assert 'new TrainingJob' in e.stderr,e.stderr
        print('Live API accepted Helm objects, enforced immutable CRD and RBAC, persisted a single owned GPU Job and status.')
if __name__=='__main__':
    exercise()
