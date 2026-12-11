import statistics
from runtime import *
import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import GRPOConfig
from fugu_ultra_repro.chunked_grpo import ChunkedGRPOTrainer
from fugu_ultra_repro.algorithms import algorithm_config
from fugu_ultra_repro.inference_checkpoint import save_inference_checkpoint

class Trainer(ChunkedGRPOTrainer):
    def create_scheduler(self,num_training_steps,optimizer=None):
        return super().create_scheduler(100,optimizer)

def main():
    root=OUT/'grpo'
    if (root/'completed.json').exists():return
    workers=Workers('grpo')
    ck=BASE/'checkpoint-50'
    model=AutoModelForCausalLM.from_pretrained(ck,local_files_only=True,dtype=torch.float32,attn_implementation='sdpa')
    tok=AutoTokenizer.from_pretrained(ck,local_files_only=True)
    tok.padding_side='left';tok.pad_token=tok.eos_token
    tasks={r['id']:r for r in rows(OUT/'train.jsonl')}
    data=Dataset.from_list([dict(task_id=k,prompt=prompt(tok,t['question'],range(4))) for k,t in tasks.items()])
    config=GRPOConfig(output_dir=str(root/'trainer'),max_steps=200,per_device_train_batch_size=1,gradient_accumulation_steps=64,num_generations=16,max_completion_length=1024,learning_rate=1e-6,lr_scheduler_type='cosine',warmup_ratio=.03,**{**algorithm_config('grpo'),'scale_rewards':'none'},temperature=1.,top_p=1.,top_k=0,num_iterations=1,bf16=True,gradient_checkpointing=True,optim='adamw_torch_fused',save_strategy='steps',save_steps=8,save_total_limit=1,logging_steps=1,report_to='none',seed=7,data_seed=7,ignore_data_skip=True,use_vllm=False,remove_unused_columns=False,dataloader_num_workers=0)
    actual=0
    group_end=0
    def snapshot(level,step,cost):
        dest=root/f'model-{level}'
        if dest.exists():return
        path=save_inference_checkpoint(trainer.accelerator.unwrap_model(trainer.model),tok,root/f'export-{level}',step)
        path.rename(dest);save(root/f'budget-{level}.json',dict(step=step,actual=cost,limit=level))
    class Capture(TrainerCallback):
        def on_step_end(self,args,state,control,**kwargs):
            nonlocal actual
            actual=group_end
            for level in LEVELS:
                if level==actual:snapshot(level,state.global_step,actual)
    def reward(completions,task_id,**kwargs):
        nonlocal group_end
        step=trainer.state.global_step
        path=root/f'group-{step+1}.json'
        digest=hashlib.sha256(json.dumps([task_id,completions],ensure_ascii=False).encode()).hexdigest()
        archived=json.loads(path.read_text()) if path.exists() else None
        if archived and archived['digest']!=digest:
            raise RuntimeError(f'GRPO replay differs from archived generation at step {step+1}')
        def score(job):
            i,(text,tid)=job
            try:steps=parse_workflow(text,range(4))
            except InvalidWorkflow:return 0
            return correct(tasks[tid],workers.branch(tasks[tid],steps,[s.worker for s in steps],f'update-{step+1}-{i}'))
        try:
            values=archived['rewards'] if archived else parallel(score,enumerate(zip(completions,task_id)))
            group_end=archived['calls'] if archived else workers.count
        finally:
            for level in LEVELS:
                stop=sys.exc_info()[0] is Exhausted
                end=workers.count if stop else group_end
                if actual<=level<end or (stop and level==end):
                    snapshot(level,step,actual)
        if len(values)!=64:raise ValueError('Expected one 64-workflow optimizer batch')
        adv=[]
        for i in range(0,64,16):
            assert len(set(task_id[i:i+16]))==1
            x=values[i:i+16];mu=statistics.mean(x)
            adv.extend((v-mu)/max(.1,statistics.stdev(x)) for v in x)
        if not archived:save(path,dict(calls=group_end,tasks=task_id,rewards=values,digest=digest))
        return adv
    trainer=Trainer(model=model,args=config,reward_funcs=reward,train_dataset=data,processing_class=tok,callbacks=[Capture()])
    # Replay committed groups from the original optimizer/RNG state. Only exact generations
    # reuse rewards; a partially executed batch recovers individual matching responses.
    try:trainer.train(resume_from_checkpoint=str(ck))
    except Exhausted:
        if workers.count!=8192:raise
    if not all((root/f'model-{level}'/'export.json').exists() for level in LEVELS):
        raise RuntimeError('Missing budget checkpoint')
    save(root/'completed.json',dict(calls=workers.count,step=trainer.state.global_step))
if __name__=='__main__':main()
