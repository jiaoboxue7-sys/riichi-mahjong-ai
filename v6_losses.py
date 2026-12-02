"""Loss numerators/counts; normalize across an entire effective batch.

Microbatches never average their own subset means. All CE rows are selected
before masking a branch, including the empty-subset case.
"""
import torch
from torch.nn import functional as F

from v6_policy import FEATURE_V1, windows

COEFFICIENTS = {'all': 1., 'discard': .50, 'riichi': .25, 'call': .25}


def is_cuda_oom(error):
    """Recognize allocator OOM and CUDA runtime OOM, not other device faults."""
    if isinstance(error, torch.cuda.OutOfMemoryError):
        return True
    accelerator_error = getattr(torch.cuda, 'AcceleratorError', ())
    message = str(error).lower()
    return isinstance(error, accelerator_error) and (
        'cuda error: out of memory' in message or 'cudaerrormemoryallocation' in message)


def supervision(actions, mask, labels):
    _, opportunity, call = windows(actions, mask, schema=FEATURE_V1)
    if (labels.dtype != torch.long or labels.shape != (len(actions),)
            or (labels < 0).any() or (labels >= actions.shape[1]).any()):
        raise ValueError('Invalid candidate labels')
    row = torch.arange(len(actions), device=actions.device)
    if not mask[row, labels].all():
        raise ValueError('Label points to invalid candidate')
    kind = actions[row, labels, :12].argmax(-1)
    discard = kind == 0
    return dict(all=torch.ones_like(discard), discard=discard,
                riichi=opportunity & (discard | (kind == 5)), call=call), kind


def denominators(actions, mask, labels, recipe, weights):
    subsets, kinds = supervision(actions, mask, labels)
    if recipe == 'old':
        return {'all': weights[kinds].sum()}
    if recipe != 'new':
        raise ValueError('Unknown recipe')
    return {key: value.sum() for key, value in subsets.items()}


def numerators(final_logits, r, actions, mask, labels, *, recipe, weights):
    subsets, kinds = supervision(actions, mask, labels)
    if final_logits.shape != mask.shape or not torch.isfinite(final_logits[mask]).all():
        raise ValueError('Nonfinite/invalid legal logits')
    # Float64 CE protects finite extreme FP32 differences from overflow.
    logits = final_logits.double().masked_fill(~mask, -torch.inf)
    all_losses = F.cross_entropy(logits, labels, reduction='none')
    if recipe == 'old':
        return {'all': (all_losses * weights[kinds]).sum()}
    if recipe != 'new' or r.shape != (len(actions),) or not torch.isfinite(r).all():
        raise ValueError('Invalid recipe/riichi logits')
    zero = final_logits[mask].double().sum() * 0
    result = {'all': all_losses.sum()}
    discard = subsets['discard']
    discard_mask = mask[discard] & (actions[discard, :, 0] == 1)
    result['discard'] = (F.cross_entropy(logits[discard].masked_fill(~discard_mask, -torch.inf),
                                        labels[discard], reduction='sum') if discard.any() else zero)
    riichi = subsets['riichi']
    result['riichi'] = (F.binary_cross_entropy_with_logits(r[riichi].double(),
                        (kinds[riichi] == 5).double(), reduction='sum') if riichi.any() else zero)
    result['call'] = all_losses[subsets['call']].sum()
    return result


def normalized_loss(sums, counts, recipe):
    coefficients = {'all': 1.} if recipe == 'old' else COEFFICIENTS
    return sum(coefficients[key] * value / counts[key].clamp_min(1)
               for key, value in sums.items())


def _backward_batch(model, inputs, labels, recipe, weights, micro_size, counts):
    from v6_policy import forward_policy
    totals = {key: 0. for key in counts}
    rs, predicted = [], []
    for start in range(0, len(labels), micro_size):
        sub = tuple(x[start:start + micro_size] for x in inputs)
        y = labels[start:start + micro_size]
        _, final, r = forward_policy(model, sub)
        sums = numerators(final, r, sub[2], sub[3], y, recipe=recipe, weights=weights)
        normalized_loss(sums, counts, recipe).backward()
        for key, value in sums.items():
            totals[key] += float(value.detach())
        _, opportunity, _ = windows(sub[2], sub[3], schema=FEATURE_V1)
        if opportunity.any():
            rs.extend(r[opportunity].detach().tolist())
            kinds = sub[2][torch.arange(len(y), device=y.device), final.argmax(-1), :12].argmax(-1)
            predicted.extend((kinds[opportunity] == 5).tolist())
    return totals, rs, predicted


def optimizer_update(model, optimizer, inputs, labels, *, recipe, weights,
                     micro_size=128, scheduler=None):
    if micro_size < 1:
        raise ValueError('micro_size must be positive')
    counts = denominators(inputs[2], inputs[3], labels, recipe, weights)
    optimizer.zero_grad(set_to_none=True)
    retry = False
    try:
        totals, rs, predicted = _backward_batch(model, inputs, labels, recipe, weights, micro_size, counts)
    except RuntimeError as error:
        # Retry only forward/backward OOM, before any optimizer mutation.
        if not is_cuda_oom(error) or inputs[0].device.type != 'cuda' or micro_size != 128:
            raise
        retry = True
    if retry:
        # Leave the except block first: its traceback retains failed CUDA tensors.
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        micro_size = 64
        totals, rs, predicted = _backward_batch(model, inputs, labels, recipe, weights, micro_size, counts)
    parameters = [p for p in model.parameters() if p.requires_grad]
    grad_norm = torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
    if scheduler is not None:
        scheduler.step()  # set the LR for this update, including first warmup step
    optimizer.step()
    return {'numerators': totals, 'counts': {k: float(v) for k, v in counts.items()},
            'grad_norm_before_clip': float(grad_norm), 'r': rs, 'predicted_riichi': predicted,
            'micro_size': micro_size}
