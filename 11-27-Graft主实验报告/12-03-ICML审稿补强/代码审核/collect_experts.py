"""Formal Track 3 new specialists and author/same-family/cross-family checks."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
from pathlib import Path
import tempfile

from collect_base import arguments, rows_for, split_arguments
from gpu_holders import Lease, install_signal_handlers
from phase_gate import require_approval, sha, signed
from probe_local_pool import Model, Service, expert_rollout, save


def verification(service, row, base):
    prompt = ("Judge whether the proposed answer fully answers the question. Respond with exactly "
              f"one word, Yes or No.\nQuestion: {row['question']}\n"
              f"Proposed answer: {base['terminal_answer']}\nVerdict:")
    payload = {"model": service.model.name, "messages": [{"role": "user", "content": prompt}],
               "temperature": 0., "max_tokens": 1, "logprobs": True, "top_logprobs": 20}
    if service.model.thinking_option:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    res = service.client.post("/v1/chat/completions", json=payload)
    res.raise_for_status()
    content = res.json()["choices"][0]["logprobs"]["content"]
    candidates = content[0]["top_logprobs"] if content else []
    top = {token: max((item["logprob"] for item in candidates
                      if item["token"].strip().casefold() == token), default=None)
           for token in ("yes", "no")}
    return top


def peer_index(roles, author):
    count = len(roles)
    if count != 3 or not 0 <= author < count:
        raise ValueError("Unexpected worker identity")
    return {"self": author, "same_family": [i for i, family in enumerate(roles)
            if i != author and family == roles[author]],
            "cross_family": [i for i, family in enumerate(roles) if family != roles[author]]}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    arguments(cli)
    split_arguments(cli)
    cli.add_argument("--base", type=Path, required=True)
    cli.add_argument("--base-sha256", required=True)
    args = cli.parse_args()
    if not args.split:
        cli.error("--split is required")
    require_approval(args.approval, args.approval_sha256, "track3-collect-experts", {
        "collector": Path(__file__), "models": args.models, "panel": args.panel / "manifest.json",
        "base": args.base})
    rows = rows_for(args)
    base = signed(args.base, args.base_sha256)
    panel_sha = sha((args.panel / "manifest.json").read_bytes())
    if (base["panel_sha256"], base["split"]) != (panel_sha, args.split) or any(
        a["id"] != b["id"] for a, b in zip(rows, base["rows"], strict=True)
    ):
        raise ValueError("Base receipt belongs to a different split")
    models = json.loads(args.models.read_bytes())
    old = [Model(**config) for config in models["old"]]
    expert = [Model(**config) for config in models["candidates"]]
    args.out.mkdir(mode=0o700)
    with tempfile.TemporaryDirectory(prefix="icml-experts-") as temporary:
        for model in expert:
            with Lease(model.devices, args.out, model.name) as devices, (
                Service(model, args.vllm_python, devices, Path(temporary), args.out)
            ) as service, ThreadPoolExecutor(max_workers=4) as pool:
                service.ready()
                scores = list(pool.map(lambda pair: expert_rollout(*pair, service), zip(rows, base["rows"])))
            save(args.out / f"{model.name}.json", {"split": args.split, "panel_sha256": panel_sha, "rows": scores})
        roles = ("qwen", "gemma", "qwen")
        with Lease([0, 1, 2], args.out, "verify") as devices, ExitStack() as stack, (
            ThreadPoolExecutor(max_workers=4)
        ) as pool:
            services = [stack.enter_context(Service(w, args.vllm_python, devices, Path(temporary), args.out))
                        for w in old]
            list(pool.map(Service.ready, services))

            def one(pair):
                item, trace = pair
                return {"id": item["id"], "groups": peer_index(roles, trace["terminal_worker"]),
                        "one_token": [verification(s, item, trace) for s in services]}

            results = list(pool.map(one, zip(rows, base["rows"])))
        save(args.out / "verification.json", {"split": args.split, "panel_sha256": panel_sha, "rows": results})


if __name__ == "__main__":
    install_signal_handlers()
    main()
