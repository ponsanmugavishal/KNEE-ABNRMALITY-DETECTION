"""Workflow/access regression checks. No model training or model changes."""
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import numpy as np

import workstation as w


class WorkstationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.old_data = w.DATA
        w.DATA = Path(self.temp.name)
        w.initialize()
        w.login_attempts.clear()
        self.a = TestClient(w.app)
        self.b = TestClient(w.app)
        self.password = "A-test-password-only-2026"
        with w.db() as conn:
            w.add_user(conn, 'reviewer', 'Demo Reviewer', self.password)
            w.add_user(conn, 'second', 'Second Reviewer', self.password)
        for client, username in ((self.a,'reviewer'),(self.b,'second')):
            client.post('/api/login',json={'username':username,'password':self.password}).raise_for_status()
            client.headers['x-csrf-token'] = client.get('/api/session').json()['csrf']

    def tearDown(self):
        self.a.close()
        self.b.close()
        w.DATA = self.old_data
        self.temp.cleanup()

    def create_case(self):
        volume = io.BytesIO()
        np.save(volume, np.zeros((16,256,256),dtype=np.uint8), allow_pickle=False)
        r=self.a.post('/api/cases',data={'patient_id':'DEMO-001','patient_name':'Fictional Case','side':'Not specified'},
                      files={p:(p+'.npy',volume.getvalue(),'application/octet-stream') for p in w.PLANES})
        self.assertEqual(r.status_code,200,r.text)
        return r.json()['id']

    def analyzed(self,case_id):
        result={'scores':[.8,.6,.2],'thresholds':[.5,.5,.5],'decisions':['found','found','not found'],
                'planes':{p:[.8,.6,.2] for p in w.PLANES},'truth':None,'generated':w.now(),
                'highlights':{p:{t:{'available':False,'slice':0} for t in w.TASKS} for p in w.PLANES}}
        with w.db() as conn:
            conn.execute("UPDATE cases SET status='review',result=? WHERE id=?",(json.dumps(result),case_id))

    def test_auth_csrf_and_account_isolation(self):
        case_id=self.create_case()
        with TestClient(w.app) as anon:
            self.assertEqual(anon.get('/api/cases').status_code,401)
            self.assertEqual(anon.get(f'/api/cases/{case_id}/image/axial/0').status_code,401)
        for route in (f'/api/cases/{case_id}',f'/api/cases/{case_id}/image/axial/0',f'/api/cases/{case_id}/report'):
            self.assertEqual(self.b.get(route).status_code,404)
        self.assertEqual(self.b.post(f'/api/cases/{case_id}/analyze').status_code,404)
        self.assertEqual(self.b.get('/api/cases').json(),[])
        self.assertEqual(self.a.post('/api/logout',headers={'x-csrf-token':'wrong'}).status_code,403)
        self.assertEqual(self.a.post('/api/logout',headers={'origin':'https://example.org'}).status_code,403)
        self.assertEqual(self.a.post('/api/setup',json={'username':'intruder','name':'X','password':self.password}).status_code,403)
        self.a.post('/api/logout').raise_for_status()
        self.assertFalse(self.a.get('/api/session').json()['authenticated'])

    def test_browser_cannot_claim_first_account(self):
        with w.db() as conn:
            conn.execute('DELETE FROM sessions')
            conn.execute('DELETE FROM users')
        with TestClient(w.app) as anon:
            self.assertTrue(anon.get('/api/session').json()['needs_setup'])
            r = anon.post('/api/setup', json={'username':'intruder','name':'X','password':self.password})
            self.assertEqual(r.status_code,403)
        with w.db() as conn:
            self.assertEqual(conn.execute('SELECT COUNT(*) FROM users').fetchone()[0],0)

    def test_review_lifecycle_preserves_scores_and_history(self):
        case_id=self.create_case()
        payload={'notes':'Reviewed fictional scan.','decisions':{t:'Agree with model' for t in w.TASKS},'complete':True}
        self.assertEqual(self.a.post(f'/api/cases/{case_id}/review',json=payload).status_code,409)
        self.analyzed(case_id)
        before=self.a.get(f'/api/cases/{case_id}').json()['result']
        bad={**payload,'decisions':{t:'Not reviewed' for t in w.TASKS}}
        self.assertEqual(self.a.post(f'/api/cases/{case_id}/review',json=bad).status_code,400)
        draft={**payload,'complete':False}
        self.a.post(f'/api/cases/{case_id}/review',json=draft).raise_for_status()
        self.a.post(f'/api/cases/{case_id}/review',json=payload).raise_for_status()
        case=self.a.get(f'/api/cases/{case_id}').json()
        self.assertEqual(case['status'],'completed')
        self.assertEqual(case['result'],before)
        self.assertEqual(self.a.post(f'/api/cases/{case_id}/review',json=draft).status_code,409)
        exported=self.a.get(f'/api/cases/{case_id}/report')
        self.assertEqual(exported.status_code,200)
        self.assertTrue(exported.content.startswith(b'%PDF'))
        self.a.post(f'/api/cases/{case_id}/reopen').raise_for_status()
        case=self.a.get(f'/api/cases/{case_id}').json()
        self.assertEqual(case['status'],'review')
        self.assertIsNone(case['reviewed_at'])
        self.assertTrue(any('Review completed' in x['action'] and 'Reviewed fictional scan.' in x['detail'] for x in case['audit']))

    def test_validation_and_recovery(self):
        result=self.a.post('/api/cases',data={'patient_id':'X','patient_name':'Y','side':'Left'},files={'axial':('bad.npy',b'invalid')})
        self.assertEqual(result.status_code,400)
        result=self.a.post('/api/cases',data={'patient_id':'X','patient_name':'Y','side':'Left'},
                           files={p:('bad.npy',b'invalid') for p in w.PLANES})
        self.assertEqual(result.status_code,400)
        self.assertEqual(list((w.DATA/'cases').iterdir()),[])
        case_id=self.create_case()
        with patch.object(w.pool,'submit') as submit:
            self.a.post(f'/api/cases/{case_id}/analyze').raise_for_status()
            self.assertEqual(self.a.post(f'/api/cases/{case_id}/analyze').status_code,409)
            submit.assert_called_once()
        self.assertEqual(self.a.get(f'/api/cases/{case_id}/image/axial/99').status_code,404)
        self.assertEqual(self.a.get(f'/api/cases/{case_id}/report').status_code,409)
        w.initialize()
        self.assertEqual(self.a.get(f'/api/cases/{case_id}').json()['status'],'failed')
        self.assertEqual(self.a.get(f'/api/cases/{case_id}/image/axial/0').status_code,200)
        with w.db() as conn:
            user=conn.execute("SELECT * FROM users WHERE username='reviewer'").fetchone()
            self.assertNotEqual(user['password_hash'],self.password)


if __name__ == '__main__':
    unittest.main()
