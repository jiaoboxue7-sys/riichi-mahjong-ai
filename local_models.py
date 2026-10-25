"""Discover local saved policies and describe their recorded training progress."""
from datetime import datetime
from pathlib import Path


FORMATS = {
    'defensive-afterstate-v1': ('defensive', '防守模型'),
    'public-event-multitask-v1': ('event', '事件模型'),
    'full-policy-v1': ('full', '完整策略'),
    'frozen-event-ablation-v1': ('ablation', '消融模型'),
}


def model_catalog(root):
    import torch
    root = Path(root).resolve()
    items, errors = [], []
    for path in sorted(root.rglob('*.pth')):
        if not path.resolve().is_relative_to(root):
            continue
        relative = path.relative_to(root).as_posix()
        try:
            saved = torch.load(path, map_location='cpu', weights_only=True)
            family, title = FORMATS.get(saved.get('format'), (None, None))
            if family is None:
                family = saved.get('architecture')
                if family not in ('mlp', 'transformer'):
                    if relative in ('mahjong_model.pth', 'mahjong_model_multi.pth'):
                        family = 'mlp'
                    else:
                        continue
                title = family.upper() + '（仅学习弃牌）'
            stage = {'initial': '本阶段训练前', 'initialized': '策略初始化后',
                     'best': '验证集最佳', 'best_validation_bc': '模仿验证最佳',
                     'last': '最近保存'}.get(path.stem, path.stem)
            progress = []
            if 'epoch' in saved:
                progress.append(f"第 {saved['epoch']} 轮" +
                                (f" / 共 {saved['epochs']} 轮" if 'epochs' in saved else ''))
            if 'games' in saved:
                progress.append(f"已训练 {saved['games']} 局")
            if saved.get('stage'):
                progress.append(str(saved['stage']))
            detail = ' · '.join(progress) or '未记录轮数'
            items.append(dict(id=relative, family=family,
                              label=f'{title} · {relative} · {stage} · {detail}',
                              progress=detail, stage=stage,
                              modified=datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec='seconds')))
        except Exception as exc:
            errors.append(f'{relative}: {type(exc).__name__}: {exc}')
    return dict(models=items, errors=errors)


def load_agent(root, item):
    import torch
    torch.set_num_threads(2)
    path = Path(root) / item['id']
    family = item['family']
    if family == 'defensive':
        from defensive_policy import DefensiveAgent as Agent
    elif family == 'event':
        from event_policy import EventAgent as Agent
    elif family == 'full':
        from full_policy import FullPolicyAgent as Agent
    elif family == 'ablation':
        from ablation_policy import AblationAgent as Agent
    else:
        from match_agents import NeuralDiscardAgent
        return NeuralDiscardAgent(family, path)
    return Agent(checkpoint=path)
