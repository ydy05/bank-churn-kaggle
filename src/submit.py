"""Manual Kaggle submission client.

The bundled kaggle SDK sends multipart bodies that this competition's endpoint
rejects with 403; plain form-encoded / JSON requests are accepted. This module
replicates the three-step flow (create upload URL -> PUT bytes -> create
submission) with the transport that works.
"""
import os, sys, json, time
import requests

BASE = 'https://www.kaggle.com'
TOKEN_ENV = 'KAGGLE_API_TOKEN'


def _token():
    t = os.environ.get(TOKEN_ENV)
    if t:
        return t.strip()
    p = os.path.expanduser(r'~\.kaggle\access_token')
    if os.path.exists(p):
        return open(p).read().strip()
    p2 = os.path.expanduser(r'~\.kaggle\kaggle.json')
    return json.load(open(p2))['key']


def _hdr():
    return {'Authorization': f'Bearer {_token()}', 'User-Agent': 'kaggle-api/1.7.4.5',
            'Accept': 'application/json'}


def submit(competition, file_path, message=''):
    name = os.path.basename(file_path)
    size = os.path.getsize(file_path)
    h = _hdr()
    h['Content-Type'] = 'application/x-www-form-urlencoded'
    body = f'competitionName={competition}&fileName={name}&contentLength={size}&lastModifiedEpochSeconds={int(os.path.getmtime(file_path))}'
    r = requests.post(BASE + '/api/v1/competitions/submission-url', data=body, headers=h, timeout=60)
    print('1) submission-url', r.status_code, flush=True)
    r.raise_for_status()
    meta = r.json()
    create_url, token = meta['createUrl'], meta['token']
    with open(file_path, 'rb') as f:
        data = f.read()
    r2 = requests.put(create_url, data=data, timeout=300,
                      headers={'Content-Type': 'application/octet-stream', 'Content-Length': str(size)})
    print('2) upload', r2.status_code, flush=True)
    if r2.status_code not in (200, 201):
        raise RuntimeError(f'upload failed {r2.status_code}: {r2.text[:300]}')
    h2 = _hdr()
    payload = {'competitionName': competition, 'blobFileTokens': token,
               'submissionDescription': message or name}
    ep = BASE + '/api/v1/competitions/submissions/submit/' + competition
    r3 = requests.post(ep, json=payload, headers=h2, timeout=120)
    print('3) create', r3.status_code, flush=True)
    if r3.status_code >= 400:
        r3b = requests.post(ep,
                            data={'competitionName': competition, 'blobFileTokens': token,
                                  'submissionDescription': message or name},
                            headers={**_hdr(), 'Content-Type': 'application/x-www-form-urlencoded'},
                            timeout=120)
        print('3b) create(form)', r3b.status_code, flush=True)
        r3b.raise_for_status()
        return r3b.json()
    return r3.json()


def status(competition, n=10):
    r = requests.post(BASE + '/api/v1/competitions/submissions/list',
                      json={'competitionName': competition}, headers=_hdr(), timeout=60)
    r.raise_for_status()
    subs = r.json()
    subs = subs.get('submissions', subs) if isinstance(subs, dict) else subs
    return subs[:n]


if __name__ == '__main__':
    comp = 'binary-classification-with-bank-churn-dataset'
    if len(sys.argv) > 1 and sys.argv[1] == 'status':
        print(json.dumps(status(comp), indent=2)[:3000])
    else:
        print(json.dumps(submit(comp, sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else ''), indent=2))
