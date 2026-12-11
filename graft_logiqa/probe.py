import concurrent.futures
import json
from pathlib import Path
import urllib.request as http
import urllib.error
from settings import CODE, MODEL, OUT

def probe():
    config=json.loads((CODE/'configs/experiment-additional-worker.json').read_text())
    assert config['model']==MODEL
    key=Path(config['api_key_file']).read_text().strip()
    def ask(item):
        index,effort=item
        q=['How many binary strings of length 12 have exactly four ones, no two adjacent? Give the number only.',
           'A fair coin is tossed until two consecutive heads. What is the variance of the number of tosses? Give just the number.'][index]
        body=dict(model=MODEL,messages=[dict(role='user',content=q)],temperature=0,max_tokens=1024,reasoning_effort=effort)
        req=http.Request(config['base_url'].rstrip('/')+'/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json','Authorization':'Bearer '+key})
        row=dict(prompt=index,effort=effort)
        try:
            with http.build_opener(http.ProxyHandler({})).open(req,timeout=120) as response: d=json.load(response)
            row.update(model=d.get('model'),id=d.get('request_id'),usage=d.get('usage'),finish=d['choices'][0]['finish_reason'])
        except urllib.error.HTTPError as e:
            row.update(status=e.code,error=e.read(300).decode(errors='replace'))
        return row
    pairs=[(i,level) for i in range(2) for level in ['low','high']]+[(0,{'invalid':True})]
    with concurrent.futures.ThreadPoolExecutor(3) as pool: rows=list(pool.map(ask,pairs))
    (OUT/'gateway-probe.json').write_text(json.dumps(rows,indent=2))
    print(json.dumps(rows))
if __name__=='__main__':probe()
