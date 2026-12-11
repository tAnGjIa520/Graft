import fcntl, http.client, os, signal, subprocess, sys, time
from datetime import datetime,timezone
from pathlib import Path
from collect_specialists import ROLE_MODELS, GPU3_UUID, PORT, verify_snapshot
from cache_replay import read

ROOT=Path('/mnt/shared-storage-gpfs2/solution-gpfs02/tangjia/fugu-ultra-repro/operations/p1-multi-graft-tNbcgogF')
SERVER='/mnt/shared-storage-user/tangjia/miniconda3/envs/qwen35-steer/bin/python'
CPU='/mnt/shared-storage-user/solution/tangjia/miniconda3/envs/conductor-accel-train/bin/python'
SRC='/mnt/shared-storage-gpfs2/solution-gpfs02/tangjia/fugu-ultra-repro/operations/graft-v2-cascade-zj4w2VlP'
OLD='/mnt/shared-storage-gpfs2/solution-gpfs02/tangjia/fugu-ultra-repro/operations/graft-v21-hybrid-revised-pyyaG6QM/hybrid-lock.json'
FORMAL='/mnt/shared-storage-gpfs2/solution-gpfs02/tangjia/fugu-ultra-repro/operations/step2-graft-4dom-oe8F7Owh/formal-l8PjuQHI'
TEST='/mnt/shared-storage-gpfs2/solution-gpfs02/tangjia/fugu-ultra-repro/operations/exp1-pure-grpo-base/paired-heldout-9b-s240-98imOOJs/test.jsonl.gz'
SCORE='/mnt/shared-storage-gpfs2/solution-gpfs02/tangjia/fugu-ultra-repro/operations/exp1-pure-grpo-base/smoke-four-domains/score.py'
env_cpu={**os.environ,'CUDA_VISIBLE_DEVICES':''}
env_gpu={**os.environ,'CUDA_VISIBLE_DEVICES':'3'}
env_server={**env_gpu,'PYTHONPATH':str(ROOT)+':'+os.environ.get('PYTHONPATH',''),
    'P1_LOOPBACK_ONLY':'1','VLLM_USE_FLASHINFER_SAMPLER':'0','VLLM_NO_USAGE_STATS':'1',
    'VLLM_HOST_IP':'127.0.0.1','NCCL_SOCKET_IFNAME':'lo','GLOO_SOCKET_IFNAME':'lo',
    'DO_NOT_TRACK':'1','HF_HUB_DISABLE_TELEMETRY':'1'}

def log(*values):
    print(datetime.now(timezone.utc).isoformat(),*values,flush=True)

def state():
    cmd=['nvidia-smi','-i','3','--query-gpu=uuid,memory.used,memory.free,utilization.gpu','--format=csv,noheader,nounits']
    uuid,used,free,busy=[v.strip() for v in subprocess.check_output(cmd,text=True).strip().split(',')]
    if uuid!=GPU3_UUID:
        raise RuntimeError('GPU 3 UUID changed')
    return int(used),int(free),int(busy)

def listening():
    output=subprocess.check_output(['ss','-ltnH',f'( sport = :{PORT} )'],text=True)
    return bool(output.strip())

def gpu_clear():
    for _ in range(60):
        used,free,busy=state()
        if not used and not listening():
            log('gpu3-released',used,free,busy)
            return
        time.sleep(1)
    raise RuntimeError('GPU 3 or port 18133 is still occupied')

def ready(server,model):
    for _ in range(480):
        if server.poll() is not None:
            raise RuntimeError(f'vLLM exited {server.returncode}')
        c=http.client.HTTPConnection('127.0.0.1',PORT,timeout=2)
        try:
            c.request('GET','/v1/models')
            response=c.getresponse()
            if response.status==200:
                import json
                available=[m['id'] for m in json.loads(response.read())['data']]
                if model not in available:
                    raise RuntimeError('Unexpected loopback service on P1 port')
                return
        except (ConnectionError,TimeoutError):
            pass
        finally:
            c.close()
        time.sleep(1)
    raise TimeoutError('P1 service did not become ready')

def stop(server):
    if server.poll() is None:
        os.killpg(server.pid,signal.SIGTERM)
        try:
            server.wait(timeout=50)
        except subprocess.TimeoutExpired:
            os.killpg(server.pid,signal.SIGKILL)
            server.wait(timeout=15)
    gpu_clear()

def verify(path,role,split,smoke):
    x=read(path)
    single=8 if smoke else (400 if split=='graft_train' else 200)
    last=single-(2 if not smoke and split=='graft_train' else 0)
    if x['routes']!={'single':single,'last':last} or x['role']!=role or x['paid_requests']:
        raise ValueError(f'Coverage or cost mismatch at {path.name}')
    items=[v for r in x['rows'] for v in r['routes'].values()]
    if any(v['correct'] not in (0,1) or type(v['usage']['completion_tokens']) is not int for v in items):
        raise ValueError('Malformed score or usage')
    if smoke and not any(z['text'].strip() for z in items):
        raise ValueError('All smoke responses are empty')
    log('coverage',role,split,'smoke' if smoke else 'full',x['routes'],'think_unclosed',x['think_unclosed'],
        'nonempty',sum(bool(v['text'].strip()) for v in items),'correct',sum(v['correct'] for v in items))

def collect(role,split,smoke=False):
    suffix=['--smoke'] if smoke else []
    path=ROOT/'specialists'/f"{'smoke-' if smoke else ''}{split}-r{role}.json"
    if path.is_file():
        verify(path,role,split,smoke)
        return
    log('collect-start',role,split,'smoke' if smoke else 'full')
    cmd=[CPU,'-u','collect_specialists.py','--run','.', '--source',SRC,'--formal',FORMAL,
         '--test-file',TEST,'--score',SCORE,'--role',str(role),'--split',split,
         '--workers',('8' if smoke else ('32' if role==5 else '16')),*suffix]
    with (ROOT/f'collector-r{role}-{split}{"-smoke" if smoke else ""}.log').open('a') as file:
        subprocess.run(cmd,cwd=ROOT,env=env_gpu,stdout=file,stderr=subprocess.STDOUT,check=True)
    verify(path,role,split,smoke)

def run_role(role):
    needed=(ROOT/'specialists'/f'graft_train-r{role}.json',ROOT/'specialists'/f'graft_val-r{role}.json')
    if all(path.is_file() for path in needed):
        for path,split in zip(needed,('graft_train','graft_val')):
            verify(path,role,split,False)
        return
    if state()[0] or listening():
        raise RuntimeError('GPU 3 or port 18133 is already occupied; refusing to start a service')
    model=ROLE_MODELS[role][0]
    snapshot=verify_snapshot(role)
    args=[SERVER,'-m','vllm.entrypoints.openai.api_server','--model',snapshot,'--served-model-name',model,
        '--host','127.0.0.1','--port',str(PORT),'--max-model-len','32768','--gpu-memory-utilization','0.88',
        '--max-num-seqs',('32' if role==5 else '16')]
    if role==5:
        args+=['--reasoning-parser','deepseek_r1']
    with (ROOT/f'vllm-r{role}.log').open('a') as file:
        process=subprocess.Popen(args,cwd=ROOT,env=env_server,start_new_session=True,stdout=file,stderr=subprocess.STDOUT)
        log('vllm-start',role,process.pid)
        try:
            ready(process,model)
            log('vllm-ready',role)
            for split,smoke in (('graft_train',True),('graft_train',False),('graft_val',False)):
                collect(role,split,smoke)
        finally:
            stop(process)

def main():
    with (ROOT/'trainval-run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for role in (4,5,6):
            run_role(role)
        gpu_clear()
        log('fit-start')
        with (ROOT/'fit-run.log').open('a') as file:
            subprocess.run([CPU,'-u','run_p1_multi.py','fit','--source',SRC,'--v21-lock',OLD,'--run','.'],
                           cwd=ROOT,env=env_cpu,stdout=file,stderr=subprocess.STDOUT,check=True)
        log('fit-done')

if __name__=='__main__':
    main()
