import copy, pathlib, sys, unittest
from urllib.error import HTTPError
sys.path.insert(0,'infrastructure/operator')
import controller as c
import yaml

class API:
    jobs,resources='/jobs','/trainingjobs'
    def __init__(self):
        self.job=None
        self.calls=[]
    def request(self,path,method='GET',data=None):
        self.calls.append(method)
        if method=='POST':
            self.job=data
        elif method=='PATCH':
            self.status=data['status']
        elif not self.job:
            raise HTTPError(path,404,'missing',None,None)
        return self.job

class Reconcile(unittest.TestCase):
    def setUp(self):
        self.cr=yaml.safe_load(pathlib.Path('infrastructure/kubernetes/example.yaml').read_text())
        self.cr['metadata'].update(uid='1234',generation=1,resourceVersion='12')
        self.api=API()

    def test_lifecycle(self):
        c.reconcile(self.api,self.cr,'forge:test')
        self.assertEqual(self.api.calls,['GET','POST','PATCH'])
        self.cr['status']=self.api.status
        c.reconcile(self.api,self.cr,'forge:test')
        self.assertEqual(self.api.calls[-1],'GET')
        pod=self.api.job['spec']['template']['spec']
        self.assertFalse(pod['automountServiceAccountToken'])
        self.assertEqual(pod['containers'][0]['resources']['limits']['nvidia.com/gpu'],1)
        for phase in ['Complete','Failed']:
            self.api.job['status']={'conditions':[dict(type=phase,status='True')]}
            c.reconcile(self.api,self.cr,'forge:test')
            self.assertEqual(self.api.status['phase'],phase)
        self.api.job['metadata']['ownerReferences']=[]
        with self.assertRaises(ValueError):
            c.reconcile(self.api,self.cr,'forge:test')

    def test_paths(self):
        for uri in ('pvc://forge-datasets/../etc/passwd','pvc://secrets/keys','https://example.invalid/a'):
            self.cr['spec']['dataset']['uri']=uri
            with self.assertRaises(ValueError):
                c.render(self.cr,'forge:test')

    def test_shapes(self):
        for path in pathlib.Path('models').glob('*.config'):
            d,h,g,m,l,v=map(int,path.read_text().split()[:6])
            count=2*d*v+l*(2*d+2*d*d+2*d*(d//h)*g+3*d*m)+d
            self.assertEqual(c.NAMES[count][0],'small' if path.stem=='code' else path.stem)

if __name__=='__main__':
    unittest.main()
