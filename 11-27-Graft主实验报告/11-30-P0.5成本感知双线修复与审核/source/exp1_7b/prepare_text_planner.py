"""Export the Qwen3.5 language model for a text-only trainer and vLLM sampler."""
import argparse
import errno
import hashlib
import json
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(8)
    source, out = args.source.resolve(), args.out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    weight_index = source / 'model.safetensors.index.json'
    source_index_hash = hashlib.sha256(weight_index.read_bytes()).hexdigest()
    if out.exists():
        proof = json.loads((out/'text-export.json').read_text())
        if (proof['source'] != str(source) or proof['source_index_sha256'] != source_index_hash
                or not (out/'config.json').is_file() or not any(out.glob('*.safetensors'))):
            raise ValueError(f'Incompatible or incomplete existing text model: {out}')
        print(json.dumps(proof), flush=True)
        return

    weights = json.loads(weight_index.read_text())['weight_map']
    prefix = 'model.language_model.'
    text_weights = {('model.'+k[len(prefix):] if k.startswith(prefix) else k):(k,shard)
                    for k,shard in weights.items() if k.startswith(prefix) or k=='lm_head.weight'}
    model = AutoModelForCausalLM.from_pretrained(source, local_files_only=True, dtype=torch.bfloat16)
    if model.config.model_type != 'qwen3_5_text':
        raise ValueError(f'Expected the Qwen3.5 language model, got {model.config.model_type}')
    state = model.state_dict()
    if set(state) != set(text_weights):
        raise ValueError('Exported language-model tensor names differ from the original checkpoint')
    for shard in sorted({shard for _,shard in text_weights.values()}):
        with safe_open(source/shard, framework='pt', device='cpu') as tensors:
            for name,(raw,file) in text_weights.items():
                if file == shard and not torch.equal(state[name], tensors.get_tensor(raw).to(state[name].dtype)):
                    raise ValueError(f'Exported weights differ for {raw}')
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    proof = dict(source=str(source), source_index_sha256=source_index_hash, tensors=len(state),
                 parameters=sum(p.numel() for p in model.parameters()), model_class=type(model).__name__)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix='.qwen35-text-') as tmp:
        export = Path(tmp)/'model'
        model.save_pretrained(export)
        # Match the read permissions of the original shared language weights.
        source_read_bits = (source/next(iter(text_weights.values()))[1]).stat().st_mode & 0o044
        for weights_file in export.glob('*.safetensors'):
            weights_file.chmod(weights_file.stat().st_mode | source_read_bits)
        tokenizer.save_pretrained(export)
        (export/'text-export.json').write_text(json.dumps(proof, indent=2)+'\n')
        try:
            export.rename(out)
        except OSError as exc:
            # Another process may have finished the same atomic export first.
            if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY) or json.loads((out/'text-export.json').read_text()) != proof:
                raise
    print(json.dumps(proof), flush=True)


if __name__ == '__main__':
    main()
