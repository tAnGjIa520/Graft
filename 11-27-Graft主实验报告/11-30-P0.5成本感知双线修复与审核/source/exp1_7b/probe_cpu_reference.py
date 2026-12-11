"""Time the frozen reference on two historical trajectories without accessing CUDA."""
import gzip
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from train import model_from
from trl import GRPOTrainer

def main(root,model_path):
    torch.set_num_threads(16)
    model=model_from(model_path).cpu().eval().requires_grad_(False)
    with gzip.open(root/'prompts.jsonl.gz','rt') as stream:prompts=[json.loads(row) for row in stream]
    def cost(p):return len(p['tokens'])
    ordered=sorted(prompts,key=cost)
    chosen=[ordered[len(ordered)//2],ordered[int(.9*len(ordered))]]
    times=[]
    for row in chosen+chosen:
        plan=json.loads((root/'pure/plans'/f"{row['index']:03d}.json").read_text())
        ids=torch.tensor([row['tokens']+plan['token_ids']]);mask=torch.ones_like(ids)
        n=len(plan['token_ids']);start=time.monotonic()
        with torch.inference_mode():
            lps,_=GRPOTrainer._get_per_token_logps_and_entropies(SimpleNamespace(model_kwarg_keys={'logits_to_keep'},temperature=1.),model,ids,mask,n,batch_size=1)
        assert lps.shape==(1,n) and lps.isfinite().all()
        times.append(dict(input=len(row['tokens']),completion=n,seconds=time.monotonic()-start))
    print(json.dumps(dict(threads=16,measurements=times,device=str(next(model.parameters()).device))))
if __name__=='__main__':main(Path(sys.argv[1]),sys.argv[2])

