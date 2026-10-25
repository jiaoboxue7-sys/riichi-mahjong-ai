"""Independent validation-fitted calibrators and a fully frozen B policy wrapper."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ablation_policy import AblationAgent

FORMAT = 'danger-postcalibration-v1'
MODES = ('raw', 'platt', 'isotonic')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fit_platt(logits, labels):
    """Unweighted Bernoulli maximum likelihood, strictly positive slope.

    Newton steps optimize the convex objective in (a,b), with positive-slope
    feasibility and Armijo backtracking. No label smoothing or class weights.
    """
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if z.ndim != 1 or z.shape != y.shape or not len(z):
        raise ValueError('Expected nonempty aligned vectors')
    if not np.isfinite(z).all() or not np.isin(y, [0, 1]).all() or y.min() == y.max():
        raise ValueError('Finite logits and both binary classes required')
    a, b = 1., 0.
    def objective(aa, bb):
        t = aa*z+bb
        return float(np.mean(np.logaddexp(0, t)-y*t))
    converged = False
    for iteration in range(100):
        t = a*z+b
        p = np.exp(-np.logaddexp(0, -t))
        error, w = p-y, p*(1-p)
        gradient = np.array([np.mean(error*z), np.mean(error)])
        if np.max(np.abs(gradient)) < 1e-10:
            converged = True
            break
        hessian = np.array([[np.mean(w*z*z), np.mean(w*z)], [np.mean(w*z), np.mean(w)]])
        step = np.linalg.solve(hessian+np.eye(2)*1e-12, gradient)
        old = objective(a, b)
        rate = 1.
        for _ in range(60):
            aa, bb = np.array([a, b])-rate*step
            if aa >= 1e-8 and objective(aa, bb) <= old-1e-4*rate*np.dot(gradient, step):
                break
            rate *= .5
        else:
            raise RuntimeError('Platt positive-slope line search failed')
        a, b = float(aa), float(bb)
    if not converged:
        raise RuntimeError('Platt did not converge; do not silently use an unfinished fit')
    return dict(a=a, b=b, iterations=iteration, converged=True,
                objective='unweighted Bernoulli NLL', slope_constraint='a >= 1e-8')


def fit_isotonic(probabilities, labels):
    """Exact weighted PAVA after aggregating tied probabilities.

    Block ends become interpolation knots. Flat block interiors remain flat;
    adjacent blocks are linearly interpolated, and out-of-domain values clip.
    """
    x, y = np.asarray(probabilities, dtype=np.float64), np.asarray(labels, dtype=np.float64)
    if x.ndim != 1 or x.shape != y.shape or not len(x):
        raise ValueError('Expected nonempty aligned vectors')
    if not np.isfinite(x).all() or np.any((x < 0) | (x > 1)) or not np.isin(y, [0, 1]).all():
        raise ValueError('Invalid probabilities or labels')
    order = np.argsort(x, kind='stable'); x, y = x[order], y[order]
    starts = np.r_[0, np.flatnonzero(np.diff(x))+1]
    unique = x[starts]; counts = np.diff(np.r_[starts, len(x)])
    positives = np.add.reduceat(y, starts)
    blocks = []
    for i, (n, s) in enumerate(zip(counts, positives)):
        blocks.append([i, i, int(n), float(s)])
        while len(blocks) > 1 and blocks[-2][3]/blocks[-2][2] >= blocks[-1][3]/blocks[-1][2]:
            right = blocks.pop(); left = blocks.pop()
            blocks.append([left[0], right[1], left[2]+right[2], left[3]+right[3]])
    knots, values = [], []
    for lo, hi, n, s in blocks:
        knots.append(float(unique[lo])); values.append(s/n)
        if hi != lo:
            knots.append(float(unique[hi])); values.append(s/n)
    return dict(x=knots, y=values, unique_inputs=len(unique), blocks=len(blocks),
                interpolation='linear between block boundaries; constant outside fitted domain')


class Calibrator:
    def __init__(self, artifact, checkpoint_sha256=None, mode=None):
        if artifact.get('format') != FORMAT or artifact.get('method') not in MODES[1:]:
            raise ValueError('Unknown calibrator format')
        if artifact.get('fit_split') != 'validation' or not artifact.get('fit_game_ids'):
            raise ValueError('Only validation-fitted artifacts are permitted')
        if checkpoint_sha256 is not None and artifact['checkpoint_sha256'] != checkpoint_sha256:
            raise ValueError('Calibrator belongs to a different checkpoint')
        if mode is not None and artifact['method'] != mode:
            raise ValueError('Calibration mode/file mismatch')
        self.artifact = artifact
        self.method = artifact['method']
        params = artifact['parameters']
        if self.method == 'platt':
            if not np.isfinite([params['a'], params['b']]).all() or params['a'] <= 0:
                raise ValueError('Platt must have a finite strictly positive slope')
        else:
            x, y = np.asarray(params['x']), np.asarray(params['y'])
            if not len(x) or len(x) != len(y) or not np.isfinite(x).all() or not np.isfinite(y).all():
                raise ValueError('Invalid isotonic knots')
            if np.any(np.diff(x) <= 0) or np.any(np.diff(y) < 0) or np.any((y < 0) | (y > 1)):
                raise ValueError('Isotonic mapping must be monotone')

    @classmethod
    def load(cls, path, **kwargs):
        return cls(json.loads(Path(path).read_text(encoding='utf-8')), **kwargs)

    def transform(self, logits):
        params = self.artifact['parameters']
        if self.method == 'platt':
            return (logits.double()*params['a']+params['b']).sigmoid().to(logits.dtype)
        # Match the original float32 sigmoid used during validation fitting.
        raw = logits.sigmoid().detach().cpu().numpy()
        result = np.interp(raw, params['x'], params['y'])
        return torch.as_tensor(result, dtype=logits.dtype, device=logits.device)


class FrozenCalibratedPolicy:
    """Intercept only the actor's six probability/expected-payment inputs.

    Original predict() and all upstream modules stay unchanged. Temporary hooks
    capture danger/payment outputs; they are removed even when a call fails.
    Instances are used sequentially within one match worker, never concurrently.
    """
    def __init__(self, model, calibrator=None, audit=False):
        if model.variant != 'B':
            raise ValueError('This experiment is registered for B only')
        self.network = model.eval().requires_grad_(False)
        self.calibrator = calibrator
        self.audit = audit
        self.audit_features = None

    def predict(self, *args, **kwargs):
        captures = {}; handles = []
        def capture_risk(module, inputs, output):
            captures['risk'] = output
        def capture_payment(module, inputs, output):
            captures['payment'] = F.softplus(output)
        def actor_input(module, inputs):
            original = inputs[0]
            features = original
            if self.calibrator is not None:
                probabilities = self.calibrator.transform(captures['risk']) * original[:, :, 0:1]
                expected = probabilities * captures['payment']
                features = torch.cat((original[:, :, :195], probabilities, expected), -1)
            if self.audit:
                self.audit_features = (original.detach().clone(), features.detach().clone())
            return (features,)
        if self.calibrator is not None or self.audit:
            handles = [self.network.danger.register_forward_hook(capture_risk),
                       self.network.loss.register_forward_hook(capture_payment),
                       self.network.actor.register_forward_pre_hook(actor_input)]
        try:
            with torch.inference_mode():
                out = self.network.predict(*args, **kwargs)
                out['risk_probabilities'] = (out['risk_logits'].sigmoid() if self.calibrator is None
                                             else self.calibrator.transform(out['risk_logits']))
            return out
        finally:
            for handle in handles:
                handle.remove()


class CalibrationAgent(AblationAgent):
    def __init__(self, checkpoint='ablation_results/B/last.pth', mode='raw', calibrator=None, audit=False):
        if mode not in MODES:
            raise ValueError('Unknown calibration mode')
        if (mode == 'raw') != (calibrator is None):
            raise ValueError('raw needs no calibrator; calibrated modes require an independent file')
        original = AblationAgent(checkpoint=checkpoint)
        fitted = Calibrator.load(calibrator, checkpoint_sha256=sha(checkpoint), mode=mode) if calibrator else None
        self.model = FrozenCalibratedPolicy(original.model, fitted, audit=audit)
        self.mode = mode
