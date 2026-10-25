"""Write corrected report from frozen results; no training or simulation."""
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(Path(path).read_text('utf-8'))


def interval(row, scale=1):
    lo, hi = row['ci95']
    return f'[{lo*scale:+.4f}, {hi*scale:+.4f}]'


def main():
    out = Path('v4_repair')
    ab = read(out/'validation_AB_cluster_verified.json')
    vb = read(out/'test_B_vs_v3_cluster_verified.json')
    screen = read('v4_screening_B_vs_v3.json')
    games = screen['games_detail']
    groups = sorted({g['cluster'] for g in games})
    if len(groups) != 64 or len(games) != 256:
        raise ValueError('Unexpected screening shape')
    means = np.array([np.mean([g['rank'] for g in games if g['cluster'] == c]) for c in groups])
    rng = np.random.default_rng(20261021)
    draws = means[rng.integers(0, len(means), size=(5000, len(means)))].mean(1)
    ci = np.quantile(draws, [.025, .975])
    if not np.allclose(ci, screen['mean_rank_ci95'], atol=1e-12):
        raise ValueError('Screen interval did not reproduce')
    recomputed = {'games': len(games), 'clusters': len(groups), 'mean_rank': float(means.mean()),
                  'ci95': ci.tolist(), 'seed': 20261021, 'repeats': 5000,
                  'wins': sum(g['wins'] for g in games), 'rounds': sum(g['rounds'] for g in games),
                  'deal_ins': sum(g['deal_in_rounds'] for g in games),
                  'all_seeds_unique_across_clusters': len({g['seed'] for g in games}) == len(groups)}
    for original, key in (('win_rate', 'wins'), ('deal_in_rate', 'deal_ins')):
        if not np.isclose(recomputed[key]/recomputed['rounds'], screen['summary'][original]):
            raise ValueError('Screen summary mismatch')
    (out/'screening_recomputed.json').write_text(json.dumps(recomputed, indent=2), 'utf-8')
    lines = ['# v4 修订结果：联合扩容获得支持，立直护栏未通过', '',
             '修订日期：2026-10-22。三项主要指标通过；吃/碰护栏按原精确动作命中口径通过；立直召回护栏未通过。',
             '本次未启动 v5、未重训 v4、未新增对局。', '',
             '## 修订与来源', '',
             '原报告保留在 [original_sources/V4_RESULTS.md](v4_repair/original_sources/V4_RESULTS.md)。',
             '历史 JSON、旧预测、数据与权重不覆盖。本次从现有 checkpoint 重新只读评分，导出带牌谱 ID、决策序号、候选签名和来源哈希的 v2 预测。',
             '修正统计：[A/B 验证集](v4_repair/validation_AB_cluster_verified.json)、[v3/B 测试集](v4_repair/test_B_vs_v3_cluster_verified.json)。', '',
             '## 预注册指标', '',
             '| 指标 | B | 阈值 | 判定 |', '|---|---:|---:|---|',
             '| 验证加权 NLL | 0.509373 | ≤0.600 | 通过 |',
             '| 验证精确动作匹配 | 76.9967% | ≥73.5% | 通过 |',
             '| 测试精确动作匹配 | 77.4880% | ≥74.5% | 通过 |',
             '| 立直召回 | 359/382 = 93.9791% | ≥94.0% | 未通过 |', '',
             '立直达到阈值至少需 360/382，即差一个正确样本；不声称与 v3 等效。', '',
             '## 配对牌谱聚类区间', '',
             '固定 bootstrap 种子 20261022，5,000 次，整场牌谱配对重采样；总体仍按动作计权。每次重新计算加权损失的分子与分母。', '',
             '| 对比 | 样本/牌谱簇 | 匹配率差（pp）及 95% CI | 加权 NLL 差及 95% CI |',
             '|---|---:|---|---|']
    for name, result in [('A → B（验证）', ab), ('v3 → B（测试）', vb)]:
        acc, loss = result['game_cluster']['accuracy'], result['game_cluster']['weighted_nll']
        lines.append(f'| {name} | {result["samples"]}/{acc["clusters"]} | {acc["difference"]*100:+.4f} {interval(acc,100)} | {loss["difference"]:+.6f} {interval(loss)} |')
    lines += ['', '验证集日期为 20261001，测试集日期为 20261010，各只有一个日期簇，无法估计跨日期泛化区间；日期分析 JSON 的区间为 null，不能把单日期的退化区间当成证据。无玩家隔离。',
              '旧样本级 bootstrap 区间仅作历史补充。样本级 McNemar 的独立性假设不满足，只描述不一致命中：A/B b=2033、c=4583、n=6616；v3/B b=1397、c=2780、n=4177。',
              '结论限定于本次单训练种子、现有数据与优化配方下的宽度/深度联合改变，不区分宽与深，不证明容量是唯一瓶颈。验证集已参与选权，区间不包含选权或跨训练种子的不确定性。', '',
              '## 分类指标定义与结果', '',
              '精确动作匹配 = 精确候选命中数/真实类别数；种类召回 = 预测种类正确数/真实类别数；种类精确率 = 预测种类正确数/该种类预测数。',
              '原报告的“精确率”是精确候选命中数/该种类预测数，现命名为“每次该类预测的精确动作命中率”。吃牌可能种类正确而候选错误，两者不能混用。', '',
              '| 类别 | support | v3→B 精确匹配 | v3→B 种类精确率 | v3→B 每次该类预测精确命中率 |',
              '|---|---:|---|---|---|']
    for kind, row in vb['by_kind'].items():
        def pair(key):
            x = row[key]
            return f'{x["a"]:.2%} → {x["b"]:.2%}' if x else '无预测，分母为零'
        lines.append(f'| {kind} | {row["support"]} | {pair("exact_match")} | {pair("kind_precision")} | {pair("exact_hits_per_predicted_kind")} |')
    lines += ['', '吃/碰预注册护栏保持原口径，不事后切换分子。叫牌预测量下降、原口径精确命中率上升，但吃/碰/立直召回存在取舍。稀有杠类不足以判断泛化。各分类聚类区间与有效重采样次数见 JSON。', '',
              '## 对局筛查复算', '',
              f'B 单席对三个 v3，共 256 场、64 个牌山簇。均值 {means.mean():.6f}，按簇 5,000 次 bootstrap 的 95% CI {ci.tolist()}，与原记录一致。详见 [复算结果](v4_repair/screening_recomputed.json)。',
              '相对理论平均顺位基准 2.5 的偏移约 −0.383，不是两个实测评估臂之间的配对差。结果支持此固定对手配置下的优势，不能外推通用棋力。',
              '四座位点估计接近，不证明无座位偏差。哈希种子唯一、首局事件指纹跨簇无重复，不等于核验所有局牌山独立。', '',
              '## 训练协议、测试集使用与因果边界', '',
              'A/B 同数据 manifest、类别权重、种子、AdamW 配方与计划 32 轮 cosine；A 实际完成 32 轮、最佳 32 轮，B 因早停完成 30 轮、最佳 26 轮，不能写成实际更新预算完全相等。初始化均为从零。',
              'A 已输出测试集分数，偏离原计划“A 不跑测试”。旧脚本还会自动评分初始与最佳模型，因此“第三次使用”只能解释为版本层面的历史说法，精确评分/查看次数未知。',
              '本修订额外只读评分了现有测试集两次（v3、B 各一次），用于重建可信样本身份，不用于调参或选权。旧测试集继续用于回归，新独立泛化结论需要另行冻结的新日期测试集；本任务未抓取新数据。',
              'A 与 v3 的约 1.5 pp 差异属于完整配方差异，不能归因于 warm start 或恒定学习率的独立贡献。轮内带增强训练损失与轮末验证损失不能直接量化泛化间隙。', '',
              '## 工程验证', '',
              '数据管线瓶颈、加速和内存结论以 [PIPELINE_REPORT.md](v4_repair/PIPELINE_REPORT.md) 的实测为准；未实测前不承诺个位数秒。',
              '复现步骤见 [修订运行说明](v4_repair/REPRODUCE.md)。历史方案保留，仅追加事后勘误。', '']
    Path('V4_RESULTS.md').write_text('\n'.join(lines), 'utf-8')
    for name in ('TRAINING_PLAN_v4.md', 'RUNBOOK_V4.md'):
        p = Path(name)
        marker = '## 2026-10-22 事后勘误（不改变预注册规则）'
        content = p.read_text('utf-8')
        if marker not in content:
            p.write_text(content+'\n\n'+marker+'\n\n'
                         '原文为历史计划/运行说明，不能当成当前执行授权。A 实际运行了测试集；B 实际早停于 30 轮。'
                         '筛查是 B 单席对三个 v3 的 256 场、64 簇，并非两臂各 256 场。'
                         '现采用牌谱聚类区间，立直护栏仍判未通过；详见 V4_RESULTS.md。'
                         '当前修复任务不安装依赖、不重训、不启动 v5。旧 compare 命令输出为历史数据，不要覆盖；'
                         '新版预测要求身份验证，详见 v4_repair/REPRODUCE.md。\n', 'utf-8')


if __name__ == '__main__':
    main()
