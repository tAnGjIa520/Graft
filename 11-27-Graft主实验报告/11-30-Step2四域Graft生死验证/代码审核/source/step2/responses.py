"""Content-addressed responses. Global and stage budgets count every attempted paid request."""
import contextlib
import fcntl
import hashlib
import json
import os
import sqlite3
import tempfile
import threading
from pathlib import Path

from protocol import PROTOCOL


REFUSAL_1301=('', 'content_filter_1301', None, '1301', 'provider_refusal')


class BudgetExceeded(RuntimeError):
    pass


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False,ensure_ascii=False).encode()


class Responses:
    def __init__(self,root,max_api_calls,limits):
        if type(max_api_calls)!=int or max_api_calls<0 or any(type(v)!=int or v<0 for v in limits.values()):
            raise ValueError('explicit nonnegative request limits required')
        self.root=Path(root)
        self.root.mkdir(parents=True,exist_ok=True)
        self.db=self.root/'requests.sqlite'
        with self.connection() as con:
            con.execute('create table if not exists policy(id integer primary key, spec blob not null)')
            con.execute('create table if not exists attempts(stage text, key text)')
            con.execute('create index if not exists stage_idx on attempts(stage)')
            con.execute('create table if not exists hits(stage text primary key, n integer not null)')
            con.execute('create table if not exists refusals(stage text, task text, source text)')
            con.execute('create table if not exists retries(stage text, key text, status integer)')
            self.replay_key=None
            receipt=self.root.parent/'probe-replay-79.json'
            if receipt.exists():
                r=json.loads(receipt.read_text())
                rows=con.execute('select stage,key from attempts where rowid in (?,?) order by rowid',
                                 (r['paid_before'],r['paid_after'])).fetchall()
                if (r['run']!=self.root.parent.name or r['stage']!='probe' or r['paid_after']!=r['paid_before']+1
                        or r['status_code']!=400 or r['provider_error_code']!='1301' or r['successful_response_cached']
                        or json.loads(r['response_excerpt'])['error']['code']!='1301'
                        or rows!=[('probe',r['request_sha256'])]*2):
                    raise ValueError('diagnostic refusal receipt does not match paid ledger')
                self.replay_key=r['request_sha256']
            spec=canonical([max_api_calls,limits])
            con.execute('insert or ignore into policy values(1,?)',(spec,))
            if con.execute('select spec from policy where id=1').fetchone()[0]!=spec:
                raise ValueError('budget contract changed across restart')
        self.maximum,self.limits=max_api_calls,dict(limits)

    @contextlib.contextmanager
    def connection(self):
        con=sqlite3.connect(self.db,timeout=90)
        try:
            with con:yield con
        finally:con.close()

    def count(self,stage=None):
        with self.connection() as con:
            if stage is None:return con.execute('select count(*) from attempts').fetchone()[0]
            return con.execute('select count(*) from attempts where stage=?',(stage,)).fetchone()[0]

    def audit(self):
        with self.connection() as con:
            attempts=dict(con.execute('select stage,count(*) from attempts group by stage'))
            retries=dict(con.execute('select status,count(*) from retries group by status'))
            hits=dict(con.execute('select stage,n from hits'))
            counts={stage:dict(occurrences=n,distinct_tasks=tasks,live=live,cache_hits=hit,from_replay_receipt=restored)
                    for stage,n,tasks,live,hit,restored in con.execute(
                    """select stage,count(*),count(distinct task),sum(source='live'),sum(source='cache'),
                              sum(source='receipt') from refusals group by stage""")}
            for stage in self.limits:
                counts.setdefault(stage,dict(occurrences=0,distinct_tasks=0,live=0,cache_hits=0,from_replay_receipt=0))
        return dict(global_limit=self.maximum,total_attempts=sum(attempts.values()),content_filter_1301=counts,
                    rate_limit_retries=retries.get(429,0),retry_attempts_by_status=retries,
                    stages={s:dict(limit=v,paid_attempts=attempts.get(s,0),cache_hits=hits.get(s,0))
                            for s,v in self.limits.items()})

    def reserve(self,stage,key,ceiling,*,retry_status=None):
        with self.connection() as con:
            con.execute('begin immediate')
            total,n=con.execute('select count(*),count(case when stage=? then 1 end) from attempts',(stage,)).fetchone()
            limit=self.limits[stage]
            if ceiling is not None:limit=min(ceiling,limit)
            if total>=self.maximum or n>=limit:raise BudgetExceeded(f'{stage} {n}/{limit}, global {total}/{self.maximum}')
            con.execute('insert into attempts values(?,?)',(stage,key))
            if retry_status is not None:
                con.execute('insert into retries values(?,?,?)',(stage,key,retry_status))

    def request(self,stage,task,idx,payload,paid,invoke,ceiling=None,*,retryable=False):
        if stage not in self.limits:raise KeyError(stage)
        model=payload['model']
        if (model=='glm-5.3-flash')!=paid:raise ValueError('inconsistent paid model flag')
        spec=[PROTOCOL,task,idx,model,payload['messages'],{k:v for k,v in payload.items() if k not in ('model','messages')}]
        key=hashlib.sha256(canonical(spec)).hexdigest()
        folder=self.root/key[:2];folder.mkdir(exist_ok=True)
        data=folder/(key+'.json')
        with (folder/(key+'.lock')).open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if data.exists():
                saved=json.loads(data.read_text())
                if saved['request']!=spec:raise RuntimeError('cache digest mismatch')
                with self.connection() as con:
                    con.execute('insert into hits values(?,1) on conflict(stage) do update set n=n+1',(stage,))
                    if paid and saved['reply']==list(REFUSAL_1301):
                        con.execute('insert into refusals values(?,?,?)',(stage,task,'cache'))
                return saved['reply']
            recovered=paid and key==self.replay_key
            if recovered:
                result=REFUSAL_1301
            else:
                if paid:self.reserve(stage,key,ceiling)
                result=invoke(lambda status:self.reserve(stage,key,ceiling,retry_status=status)) if retryable else invoke()
            with tempfile.NamedTemporaryFile(dir=folder,delete=False) as f:
                f.write(canonical(dict(request=spec,reply=result)));f.flush();os.fsync(f.fileno())
            os.replace(f.name,data)
            if paid and result==REFUSAL_1301:
                with self.connection() as con:
                    con.execute('insert into refusals values(?,?,?)',(stage,task,'receipt' if recovered else 'live'))
            return result
