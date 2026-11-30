"""CPU FP32 best-adapter updates, independent of the frozen training/evaluation code."""
import json
import math
import re

from study_configs import CONFIGS, MODEL_ID, targets


def squared_frobenius(tensor):
    import torch
    if tensor.dtype != torch.float32 or tensor.device.type != 'cpu' or not torch.isfinite(tensor).all():
        raise ValueError('Expected finite CPU FP32 weights')
    # BA is computed in FP32; FP64 reduction avoids unnecessary accumulation error.
    return tensor.double().square().sum().item()


def matrix_norms(base, a, b, scaling):
    import torch
    if (not math.isfinite(scaling) or scaling <= 0 or
            base.ndim != 2 or a.ndim != 2 or b.ndim != 2 or
            (b.shape[0], a.shape[1]) != tuple(base.shape) or b.shape[1] != a.shape[0]):
        raise ValueError('Invalid adapter dimensions/scaling')
    for tensor in (base, a, b):
        squared_frobenius(tensor)
    with torch.inference_mode(), torch.autocast('cpu', enabled=False):
        delta = scaling * (b @ a)
    base_sq, delta_sq = squared_frobenius(base), squared_frobenius(delta)
    if base_sq <= 0:
        raise ValueError('Zero base norm has no relative update')
    return {'base_sq_frobenius': base_sq, 'delta_sq_frobenius': delta_sq,
            'relative_frobenius': math.sqrt(delta_sq/base_sq)}


def aggregate_norms(rows):
    if not rows:
        raise ValueError('Cannot aggregate an absent adapter group')
    base = math.fsum(r['base_sq_frobenius'] for r in rows)
    delta = math.fsum(r['delta_sq_frobenius'] for r in rows)
    return {'matrices': len(rows), 'base_sq_frobenius': base,
            'delta_sq_frobenius': delta, 'relative_frobenius': math.sqrt(delta/base)}


def validate_adapter_recipe(recipe, method, revision):
    config = CONFIGS[method]
    if method == 'LP':
        raise ValueError('LP has no LoRA update matrices')
    selected = targets(config)
    patterns = {'^'+re.escape(name): spec[0] for name, spec in selected.items()}
    # PEFT save_pretrained may minimize full target names to equivalent suffixes.
    # Resolve those suffixes against every eligible ViT linear module before comparing.
    resolved = {name for name in targets(CONFIGS['B-16'])
                if any(name == suffix or name.endswith('.'+suffix) for suffix in recipe['target_modules'])}
    if (recipe['base_model_name_or_path'] != MODEL_ID or recipe['revision'] != revision or
            recipe['rank_pattern'] != patterns or recipe['alpha_pattern'] != patterns or
            resolved != set(selected) or
            recipe['r'] != (config.r_attn or config.r_mlp) or
            recipe['lora_alpha'] != recipe['r'] or recipe['fan_in_fan_out'] or
            recipe['use_rslora'] or recipe['use_dora'] or recipe.get('lora_bias', False) or
            recipe['bias'] != 'none' or recipe['modules_to_save'] != ['classifier']):
        raise ValueError('Adapter recipe differs from the registered alpha=r LoRA')
    return selected


def adapter_norms(directory, method, base_weights, revision):
    """Validate exact export tensors and alpha/r pattern, excluding the saved head."""
    import torch
    from safetensors.torch import load_file
    recipe = json.loads((directory/'adapter_config.json').read_text())
    selected = validate_adapter_recipe(recipe, method, revision)
    tensors = load_file(str(directory/'adapter_model.safetensors'), device='cpu')
    prefix = 'base_model.model.'
    expected = {prefix+'classifier.weight': (101, 768), prefix+'classifier.bias': (101,)}
    for name, (rank, nin, nout) in selected.items():
        expected[prefix+name+'.lora_A.weight'] = (rank, nin)
        expected[prefix+name+'.lora_B.weight'] = (nout, rank)
    if set(tensors) != set(expected):
        raise ValueError('Unexpected/missing export tensors')
    for key, tensor in tensors.items():
        if tuple(tensor.shape) != expected[key] or tensor.dtype != torch.float32 or not torch.isfinite(tensor).all():
            raise ValueError('Invalid export tensor: '+key)
    rows = []
    for name, (rank, _, _) in selected.items():
        pattern = '^'+re.escape(name)
        scaling = recipe['alpha_pattern'][pattern]/recipe['rank_pattern'][pattern]
        group = 'attention' if '.attention.' in name else 'mlp'
        base = base_weights.get_tensor(name.removeprefix('vit.')+'.weight')
        value = matrix_norms(base, tensors[prefix+name+'.lora_A.weight'],
                             tensors[prefix+name+'.lora_B.weight'], scaling)
        rows.append({'name': name, 'layer': int(name.split('.')[3]), 'group': group,
                     'rank': rank, 'scaling': scaling, **value})
    groups = {group: aggregate_norms([r for r in rows if r['group'] == group])
              for group in ('attention', 'mlp') if any(r['group'] == group for r in rows)}
    return {'matrices': rows, 'groups': groups, 'all_active': aggregate_norms(rows)}
