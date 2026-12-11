"""A1 LoRA or A2 matched terminal-action GRPO on the reviewed adaptation table."""

import argparse
import json
import math
import multiprocessing
from pathlib import Path
import random

import torch

from gpu_holders import Lease, install_signal_handlers, register_gpu_process, unregister_gpu_process
from phase_gate import require_approval, signed


MODES = ("sft-terminal", "sft-full-plan", "grpo-vanilla", "grpo-warm-entropy")


def advantages(rewards):
    centered = rewards - rewards.mean(dim=-1, keepdim=True)
    return centered / (rewards.std(dim=-1, keepdim=True, unbiased=False) + 1.e-4)


def grpo_loss(current, old, selected, reward, entropy_bonus=0.):
    logp = current.log_softmax(dim=-1)
    sampled = logp.gather(-1, selected)
    ratio = (sampled - old).exp()
    centered = advantages(reward)
    clip = torch.clamp(ratio, .8, 1.2)
    policy = -torch.minimum(ratio * centered, clip * centered).mean()
    entropy = -(logp.exp() * logp).sum(dim=-1).mean()
    return policy - entropy_bonus * entropy


def format_input(tokenizer, content):
    text = tokenizer.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def free_prompt(question):
    from fugu_ultra_repro.math_training import planner_prompt

    prompt = planner_prompt(question, active_ids=(0, 1, 2), example_ids=(1, 2))
    old = "\n".join(f"Model {i}" for i in range(3))
    new = "\n".join(f"Model {i}" for i in range(6))
    if prompt.count(old) != 1:
        raise ValueError("Original three-worker prompt roster could not be identified")
    return prompt.replace(old, new)


def batch(tokenizer, prefix, device):
    length = max(map(len, prefix))
    pad = tokenizer.pad_token_id
    ids = torch.tensor([[pad] * (length - len(row)) + row for row in prefix], device=device)
    mask = torch.tensor([[0] * (length - len(row)) + [1] * len(row) for row in prefix], device=device)
    return ids, mask


def logits(model, tokenizer, items, tokens, bias):
    inputs, mask = batch(tokenizer, [row["prefix"] for row in items], "cuda")
    scores = model(input_ids=inputs, attention_mask=mask).logits[:, -1, tokens].float()
    return scores + bias * scores.new_tensor([0., 1., 1., 1.])


def lm_loss(model, tokenizer, examples):
    ids, masks = batch(tokenizer, [x["prefix"] + x["target"] for x in examples], "cuda")
    labels = ids.clone()
    for i, row in enumerate(examples):
        labels[i, : ids.shape[1] - len(row["target"])] = -100
    return model(input_ids=ids, attention_mask=masks, labels=labels).loss


def hooks(tokenizer, rows, mode):
    for row in rows:
        prompt = row["constrained_prompt"]
        if mode == "sft-full-plan":
            prompt = free_prompt(row["question"])
        row["prefix"] = format_input(tokenizer, prompt)
        if mode == "sft-full-plan":
            row["target"] = tokenizer(row["tuned_plan"], add_special_tokens=False)["input_ids"] + [
                tokenizer.eos_token_id]
        else:
            row["target"] = [row["target_role"]]
        if len(row["prefix"]) + len(row["target"]) > 8192:
            raise ValueError("A training example exceeds the registered context budget")
    return rows


def initialize_bias(model, tokenizer, rows, ids):
    odds = []
    with torch.no_grad():
        for i in range(0, len(rows), 8):
            score = logits(model, tokenizer, rows[i:i+8], ids, 0.)
            odds.append(torch.logsumexp(score[:, 1:], dim=1) - score[:, 0])
    target = math.log(.20 / .80)
    return target - torch.cat(odds).median().item()


def fit(config, inputs, out, device_uuid):
    import os
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    os.environ["CUDA_VISIBLE_DEVICES"] = device_uuid
    mode = config["mode"]
    if mode == "sft-full-plan":
        from fugu_ultra_repro import math_training
        math_training.REFERENCE = Path(config["references"])
    checkpoint = config["checkpoint"]
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False,
              torch_dtype=torch.bfloat16).to("cuda")
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0., task_type="CAUSAL_LM",
                   target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
    train = hooks(tokenizer, inputs["splits"]["graft_train"]["eligible"], mode)
    val = hooks(tokenizer, inputs["splits"]["graft_val"]["eligible"], mode)
    encoded = [tokenizer(str(i), add_special_tokens=False)["input_ids"] for i in range(4)]
    if any(len(ids) != 1 for ids in encoded) or len({ids[0] for ids in encoded}) != 4:
        raise ValueError("The action grammar requires four distinct single-token roles")
    ids = [value[0] for value in encoded]
    warm = mode == "grpo-warm-entropy"
    warm_bias = torch.nn.Parameter(torch.tensor(initialize_bias(model, tokenizer, train, ids) if warm else 0.,
                                                device="cuda"), requires_grad=warm)
    learning = list(p for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW([*learning, warm_bias] if warm else learning, lr=config["learning_rate"])
    rng = random.Random(config["seed"])
    best, best_step = -math.inf, 0
    generation = torch.Generator(device="cuda").manual_seed(config["seed"])
    action_samples = 0
    with (out / "metrics.jsonl").open("x") as stream:
        for step in range(1, config["steps"] + 1):
            model.train()
            examples = rng.sample(train, config["batch_size"])
            adoption = None
            if mode == "sft-full-plan":
                loss = lm_loss(model, tokenizer, examples)
            else:
                current = logits(model, tokenizer, examples, ids, warm_bias)
                adoption = float(current.detach().softmax(-1)[:, 1:].sum(dim=1).mean())
                if mode == "sft-terminal":
                    reference = torch.tensor([x["target_role"] for x in examples], device="cuda")
                    loss = torch.nn.functional.cross_entropy(current, reference)
                else:
                    targets = torch.tensor([x["utility"] for x in examples], device="cuda")
                    with torch.no_grad():
                        old = current.detach().log_softmax(dim=-1)
                        chosen = torch.multinomial(old.exp(), config["group_size"], replacement=True, generator=generation)
                        outcomes = targets.gather(-1, chosen)
                    action_samples += chosen.numel()
                    loss = grpo_loss(current, old.gather(-1, chosen), chosen, outcomes,
                                     config["entropy_beta"] if warm else 0.)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(learning, 1.)
            optimizer.step()
            value = None
            if step % config["eval_interval"] == 0 or step == config["steps"]:
                model.eval()
                values = []
                with torch.no_grad():
                    for i in range(0, len(val), config["batch_size"]):
                        group = val[i:i+config["batch_size"]]
                        if mode == "sft-full-plan":
                            values.extend([-float(lm_loss(model, tokenizer, group))] * len(group))
                        else:
                            chosen = logits(model, tokenizer, group, ids, warm_bias).argmax(dim=1).tolist()
                            values.extend(row["utility"][j] for row, j in zip(group, chosen, strict=True))
                value = sum(values) / len(values)
                if value > best + 1.e-12:
                    best, best_step = value, step
                    destination = out / f"validation-best-at-{step}"
                    model.save_pretrained(destination)
                    with (destination / "router-metadata.json").open("x") as metadata:
                        json.dump({"bias": float(warm_bias.detach()), "tokens": ids, "mode": mode}, metadata)
            stream.write(json.dumps({"step": step, "loss": float(loss.detach()), "new_worker_probability": adoption,
                                     "validation_score": value, "best_step": best_step,
                                     "sampled_cached_actions": action_samples,
                                     "new_worker_calls_during_update": 0,
                                     "logit_bias": float(warm_bias.detach())}) + "\n")
            stream.flush()
    with (out / "selected.json").open("x") as stream:
        json.dump({"step": best_step, "mode": mode, "validation_score": best}, stream)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "dataset", "approval", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--approval-sha256", required=True)
    cli.add_argument("--dataset-sha256", required=True)
    args = cli.parse_args()
    cfg = json.loads(args.config.read_bytes())
    checks = {"trainer": Path(__file__), "config": args.config, "dataset": args.dataset}
    if cfg["mode"] == "sft-full-plan":
        reference = Path(cfg["references"])
        checks.update({"prompt": reference / "figure13.txt", "examples": reference / "examples.json"})
    require_approval(args.approval, args.approval_sha256, "track2-train", checks)
    table = signed(args.dataset, args.dataset_sha256)
    if cfg["mode"] not in MODES or cfg["mode"].startswith("grpo") and table["source"] != "local-expert-cache":
        raise ValueError("The GRPO arm requires the same signed local-expert replay table")
    if (table["splits"]["graft_train"]["assigned"], table["splits"]["graft_val"]["assigned"]) != (400, 200):
        raise ValueError("Track 2 must keep the original adaptation assignment")
    args.out.mkdir(mode=0o700)
    install_signal_handlers()
    with Lease([cfg["gpu"]], args.out, cfg["mode"]) as devices:
        worker = multiprocessing.get_context("spawn").Process(
            target=fit, args=(cfg, table, args.out, devices[cfg["gpu"]]),
        )
        worker.start()
        register_gpu_process(worker.pid)
        try:
            worker.join()
            if worker.exitcode:
                raise RuntimeError(f"Owned training process exited with code {worker.exitcode}")
        finally:
            if worker.is_alive():
                worker.terminate()
                worker.join(timeout=30)
            if worker.is_alive():
                worker.kill()
                worker.join()
            unregister_gpu_process(worker.pid)


if __name__ == "__main__":
    main()
