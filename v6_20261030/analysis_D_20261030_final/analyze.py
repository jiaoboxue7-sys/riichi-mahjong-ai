"""CPU-only audit of saved run artifacts; no model forward or training.

Inputs: completed D run, frozen v5 evaluation, and identified predictions.
Outputs: audit JSON, metrics CSV, Markdown analysis, and diagnostic curves.
Paired uncertainty resamples whole games; no test/gold files are accessed.
"""
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from v4_statistics import aligned, cluster_ratio, sha256
from evaluate_v6 import summarize, guardrails

OUT = Path(__file__).resolve().parent
RUN = ROOT / 'v6_20261030/D_20261030'
BASE = ROOT / 'v6_20261030/baseline_final'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def load_predictions(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def write_json(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def pct(value):
    return f'{value * 100:.2f}%'


def fraction(item):
    return f"{item['numerator']:,}/{item['denominator']:,} ({pct(item['value'])})"


def main():
    report = read_json(RUN / 'report.json')
    history = read_json(RUN / 'history.json')
    baseline = read_json(BASE / 'report.json')
    initial = read_json(ROOT / 'v6_20261030/report.json')
    assert report['training_complete'] is True
    assert [row['epoch'] for row in history] == list(range(1, 41))
    assert history[-1]['updates'] == report['updates'] == report['config']['update_budget'] == 188163
    assert all(np.isfinite(v['value']) for row in history for v in row['train_terms'].values())
    assert sha256(RUN / 'last.pth') == report['checkpoint_sha256']
    assert sha256(ROOT / baseline['checkpoint']) == baseline['checkpoint_sha256']
    assert sha256(ROOT / 'tenhou_data_v2/dataset_manifest.json') == report['config']['dataset_manifest_sha256']
    assert not (RUN / 'best.pth').exists()
    assert not any(row['guardrails']['passed'] for row in history)
    a = load_predictions(BASE / 'predictions.npz')
    d = load_predictions(RUN / 'predictions.npz')
    ma, md = aligned(a, d)
    assert md['checkpoint_sha256'] == report['checkpoint_sha256']
    assert ma['checkpoint_sha256'] == baseline['checkpoint_sha256']
    for data, expected in [(a, baseline['evaluation']), (d, report['evaluation'])]:
        computed = summarize(data)
        for key in ('all_action_exact', 'discard_exact', 'discard_tile', 'pure_discard_tile'):
            assert computed[key] == expected[key], key
        for key in ('nll', 'weighted_nll', 'discard_nll'):
            assert abs(computed[key] - expected[key]) < 1e-10, key
        assert computed['riichi']['matrix'] == expected['riichi']['matrix']
        assert computed['response']['matrix'] == expected['response']['matrix']
    assert len(d['label']) == 39716 and len(np.unique(d['game_id'])) == 63
    source_checks = {f: sha256(ROOT / f) == expected for f, expected in initial['source_sha256'].items()}

    selected = max(history, key=lambda row: row['evaluation']['discard_tile']['value'])
    e12, final, v5 = selected['evaluation'], report['evaluation'], baseline['evaluation']
    metrics = {}
    for key in ('all_action_exact', 'discard_exact', 'discard_tile', 'pure_discard_tile',
                'conditional_discard_exact_diagnostic'):
        metrics[key] = {'v5': v5[key], 'epoch12': e12[key], 'epoch40': final[key],
                        'epoch12_minus_v5_pp': 100 * (e12[key]['value'] - v5[key]['value']),
                        'epoch40_minus_v5_pp': 100 * (final[key]['value'] - v5[key]['value'])}

    def paired(name, an, ad, dn, dd):
        return cluster_ratio(an.astype(float), ad.astype(float), dn.astype(float), dd.astype(float),
                             d['game_id'], repeats=5000, seed=20261030)

    def tile_hit(p):
        return (p['kind'] == 0) & (p['pred_kind'] == 0) & (p['true_tile'] == p['pred_tile'])

    ones = np.ones(len(a['kind']))
    true_discard = a['kind'] == 0
    ci = {
        'discard_tile': paired('discard_tile', tile_hit(a), true_discard, tile_hit(d), true_discard),
        'all_action_exact': paired('all_action_exact', a['exact'], ones, d['exact'], ones),
        'pure_discard_tile': paired('pure_discard_tile', tile_hit(a) & a['pure_discard'], a['pure_discard'],
                                    tile_hit(d) & d['pure_discard'], d['pure_discard']),
    }
    error_loss = {}
    for name, p in [('v5', a), ('epoch40', d)]:
        losses = p['loss'].astype(float)
        wrong = ~p['exact']
        error_loss[name] = {
            'wrong_count': int(wrong.sum()), 'correct_count': int((~wrong).sum()),
            'wrong_mean_nll': float(losses[wrong].mean()), 'wrong_median_nll': float(np.median(losses[wrong])),
            'correct_mean_nll': float(losses[~wrong].mean()),
            'mean_true_probability': float(np.exp(-losses).mean()),
            'wrong_median_true_probability': float(np.median(np.exp(-losses[wrong]))),
        }
    masks = d['opportunity'] & np.isin(d['kind'], [0, 5])
    r = d['r'][masks].astype(float)
    targets = (d['kind'][masks] == 5).astype(float)
    aux = {'validation_bce_numerator': float((np.logaddexp(0., r) - targets * r).sum()),
           'validation_bce_denominator': int(masks.sum()),
           'validation_bce': float((np.logaddexp(0., r) - targets * r).mean()),
           'r_quantiles_supervised': dict(zip(['min','q05','q25','median','q75','q95','max'],
                                              np.quantile(r, [0,.05,.25,.5,.75,.95,1]).tolist()))}

    thresholds = {'discard_exact': .7255, 'pure_discard_tile': .7463, 'riichi_recall': .90,
                  'riichi_precision': .65, 'decline_recall': .70}
    def get_gate(m, key):
        if key in ('discard_exact', 'pure_discard_tile'):
            return m[key]['value']
        return m['riichi'][{'riichi_recall':'recall','riichi_precision':'precision',
                            'decline_recall':'decline_recall'}[key]]['value']
    gates = {key: {'threshold': threshold,
        'passing_epochs': [row['epoch'] for row in history if get_gate(row['evaluation'], key) >= threshold],
        'maximum': max(get_gate(row['evaluation'], key) for row in history)} for key, threshold in thresholds.items()}
    total_seconds = sum(row['seconds'] for row in history)
    output = dict(status='completed_D_single_seed_development_validation_not_accepted',
        run=str(RUN), completed_epochs=40, updates=188163, epoch_seconds_sum=total_seconds,
        training_plus_epoch_validation_hours=total_seconds/3600, metrics=metrics,
        minimum_nll_epoch=min(history,key=lambda row:row['evaluation']['nll'])['epoch'],
        minimum_weighted_nll_epoch=min(history,key=lambda row:row['evaluation']['weighted_nll'])['epoch'],
        primary_peak_epoch=selected['epoch'], passing_epochs=[], gates=gates,
        paired_epoch40_minus_v5_game_cluster=ci, error_loss=error_loss, auxiliary=aux,
        source_checks=source_checks, audit=dict(complete_budget=True, finite_logged_losses=True,
            checkpoint_hash=True, manifest_hash=True, identified_predictions_aligned=True,
            samples=39716, games=63, dates=np.unique(d['date']).tolist(), recomputed_metrics_match=True),
        saved_weights=['last.pth'], best_epoch12_weights_saved=False,
        formal_A_comparison='unavailable; no A report, v5 is historical reference only',
        caveats=['single training seed; CIs resample 63 games, not training seeds or dates',
                 'validation repeatedly used for development and model selection',
                 'epoch12 aggregate metrics only; no epoch12 prediction dump/weights for paired CI',
                 'cause of overfitting cannot be isolated without capacity/recipe controls',
                 'no test/gold reads, no model inference, no training, no gameplay'])
    write_json('analysis.json', output)
    with (OUT/'learning_curves.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        fields=['epoch','updates','lr','train_all_ce','train_discard_ce','train_riichi_bce','train_call_ce',
                'validation_nll','validation_weighted_nll','discard_tile_accuracy','pure_discard_accuracy',
                'discard_exact_accuracy','riichi_recall','riichi_precision','decline_recall',
                'response_macro_f1','r_mean','r_std','seconds']
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for row in history:
            m=row['evaluation'];t=row['train_terms']
            writer.writerow(dict(epoch=row['epoch'],updates=row['updates'],lr=row['learning_rate'],
                train_all_ce=t['all']['value'],train_discard_ce=t['discard']['value'],
                train_riichi_bce=t['riichi']['value'],train_call_ce=t['call']['value'],
                validation_nll=m['nll'],validation_weighted_nll=m['weighted_nll'],
                discard_tile_accuracy=m['discard_tile']['value'],pure_discard_accuracy=m['pure_discard_tile']['value'],
                discard_exact_accuracy=m['discard_exact']['value'],riichi_recall=m['riichi']['recall']['value'],
                riichi_precision=m['riichi']['precision']['value'],decline_recall=m['riichi']['decline_recall']['value'],
                response_macro_f1=m['response']['macro_f1'],r_mean=m['opportunity']['r_mean'],
                r_std=m['opportunity']['r_std'],seconds=row['seconds']))

    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                         'axes.spines.right':False,'pdf.fonttype':42})
    epochs=np.array([row['epoch'] for row in history])
    fig,axes=plt.subplots(2,2,figsize=(11,7.4),layout='constrained')
    blue,orange,green='#0072B2','#D55E00','#009E73'
    ax=axes[0,0]
    ax.plot(epochs,[row['train_terms']['all']['value'] for row in history],color=blue,label='Train all-action CE')
    ax.plot(epochs,[row['evaluation']['nll'] for row in history],color=orange,label='Validation NLL')
    ax.set_yscale('log');ax.set_ylabel('Cross entropy / NLL (log scale)');ax.set_title('A  Training fit vs. held-out loss',loc='left')
    ax.legend(frameon=False)
    ax=axes[0,1]
    ax.plot(epochs,[100*row['evaluation']['discard_tile']['value'] for row in history],color=blue,label='D: discard tile accuracy')
    ax.axhline(v5['discard_tile']['value']*100,color=green,ls='--',label='Frozen v5: 72.90%')
    ax.axhline(74.4,color='#666666',ls=':',label='Acceptance target: 74.40%')
    ax.scatter([12],[100*e12['discard_tile']['value']],color=blue,s=32,zorder=5)
    ax.set_ylabel('Accuracy (%)');ax.set_title('B  Primary metric peaks at epoch 12',loc='left');ax.legend(frameon=False,fontsize=9)
    ax=axes[1,0]
    for key,color,label in [('recall',orange,'Riichi recall'),('precision',blue,'Riichi precision'),('decline_recall',green,'Decline recall')]:
        ax.plot(epochs,[100*row['evaluation']['riichi'][key]['value'] for row in history],color=color,label=label)
    ax.axhline(90,color=orange,ls=':',lw=1);ax.axhline(70,color=green,ls=':',lw=1);ax.axhline(65,color=blue,ls=':',lw=1)
    ax.set_ylabel('Rate (%)');ax.set_title('C  Riichi precision / recall trade-off',loc='left');ax.legend(frameon=False,fontsize=9)
    ax=axes[1,1]
    ax.plot(epochs,[row['evaluation']['opportunity']['r_std'] for row in history],color=orange,label='Validation riichi-logit std')
    ax.set_ylabel('Auxiliary logit r: standard deviation');ax.set_title('D  Auxiliary scores become extreme',loc='left');ax.legend(frameon=False,fontsize=9)
    for ax in axes.flat:
        ax.set_xlabel('Epoch');ax.set_xlim(1,40);ax.grid(axis='y',alpha=.18)
        ax.axvline(12,color='#999999',ls='--',lw=.8,alpha=.65)
    fig.suptitle('v6 D / seed 20261030 — development validation (63 games)',fontsize=13)
    fig.savefig(OUT/'training_curves.png',dpi=180)
    fig.savefig(OUT/'training_curves.pdf')
    plt.close(fig)

    lines=['# v6 D 臂本轮训练分析','',
        '**结论：完整执行了40轮，但未通过选权护栏。第12轮出现较好的弃牌表现，随后严重退化；最终权重不宜替换v5。**','',
        '本报告仅读取已保存的训练与预测文件，未启动推理、训练或对局。所有结果均为开发验证。','',
        '## 执行与产物核验','',
        f'- seed=20261030，256/8/8，4,728,066参数，从头训练，40轮 / 188,163次更新完整一致。',
        f'- 历史逐轮耗时累计 {total_seconds/3600:.2f} 小时，包含每轮训练与验证；不等同于纯GPU更新耗时。',
        '- 权重、清单哈希及39,716条预测身份/候选签名一致，汇总指标从预测文件复算匹配。',
        '- 40轮中无合格epoch，未生成best.pth；仅保留第40轮last.pth。第12轮权重与逐条预测未保存，无法从历史JSON恢复。','',
        '## 核心指标对照','',
        '| 指标 | v5第14轮 | v6第12轮（历史峰值） | v6第40轮（实际权重） |',
        '|---|---|---|---|']
    for key,title in [('all_action_exact','全动作精确'),('discard_exact','人类弃牌精确'),
                      ('discard_tile','人类弃牌牌种（主指标）'),('pure_discard_tile','纯弃牌牌种'),
                      ('conditional_discard_exact_diagnostic','条件弃牌精确（诊断）')]:
        lines.append(f'| {title} | {fraction(v5[key])} | {fraction(e12[key])} | {fraction(final[key])} |')
    for key,title in [('nll','普通NLL'),('weighted_nll','固定旧权重NLL'),('discard_nll','真实弃牌内的合法弃牌CE')]:
        lines.append(f'| {title} | {v5[key]:.6f} | {e12[key]:.6f} | {final[key]:.6f} |')
    for key,title in [('recall','立直召回'),('precision','立直精确'),('decline_recall','放弃立直召回')]:
        lines.append(f"| {title} | {fraction(v5['riichi'][key])} | {fraction(e12['riichi'][key])} | {fraction(final['riichi'][key])} |")
    lines.extend(['',
        '- 第12轮主指标比v5高1.455个百分点、纯弃牌高0.924个百分点；这是单种子开发验证点估计，不能作为容量或新配方的独立因果证据。',
        '- 第12轮主指标距离74.40%还差14条正确预测；纯弃牌距离74.63%还差22条。立直召回350/467，要达到90%至少421条，差71条。',
        '- 第40轮主指标相对v5下降3.859个百分点，纯弃牌下降4.378个百分点。纯弃牌窗口不直接应用r偏置，证明弃牌评分本身也发生退化。','',
        '## 为什么判为明显过拟合','',
        f"第12→40轮，训练全动作CE从 {selected['train_terms']['all']['value']:.6f} 降到 {history[-1]['train_terms']['all']['value']:.6f}，验证NLL却从 {e12['nll']:.6f} 增到 {final['nll']:.6f}。主指标同时从74.35%跌到69.04%。验证普通NLL最优为第11轮，加权NLL最优为第10轮，主指标最优为第12轮：较好的阶段集中在第10–12轮。",
        '',f"错例真实标签概率：v5错例平均NLL={error_loss['v5']['wrong_mean_nll']:.4f}，末轮={error_loss['epoch40']['wrong_mean_nll']:.4f}；其概率中位数分别约 {error_loss['v5']['wrong_median_true_probability']:.3g}、{error_loss['epoch40']['wrong_median_true_probability']:.3g}。末轮给错误样本的真实动作更低概率，NLL大幅恶化符合错误置信度变极端。",'',
        f"辅助r标准差从第12轮 {e12['opportunity']['r_std']:.3f} 增至 {final['opportunity']['r_std']:.3f}。末轮训练BCE={history[-1]['train_terms']['riichi']['value']:.8f}，从1279条有监督验证窗口复算BCE={aux['validation_bce']:.4f}。这支持辅助任务本身也过拟合，但其对整体退化的因果贡献需单独消融。",'',
        '## 护栏与动作取舍','',
        '- 纯弃牌护栏74.63%在全部40轮从未达到，最高74.556%。立直召回90%也从未达到，最高89.722%。因此早停到第12轮本身仍不能让此配置达标。',
        '- 末轮通过：立直精确69.685%≥65%，放弃立直召回81.034%≥70%。未通过：弃牌精确68.597%、纯弃牌69.255%、立直召回75.803%。',
        '- 立直混淆矩阵（行立直/放弃；列立直/放弃/其他）：v5 [[442,25,0],[330,481,1]]；末轮 [[354,113,0],[154,658,0]]。错误立直减少176次，但漏立直增加88次。',
        '- 另外25条真实杠/和窗口不进入上述矩阵，末轮预测分布为立直0/弃牌1/其他24。',
        '', '## 响应窗口与弃牌变体','',
        '| 响应F1 | v5 | 第12轮 | 第40轮 |','|---|---:|---:|---:|'])
    for kind in ['chi','pon','pass']:
        lines.append(f"| {kind} | {pct(v5['response']['by_class'][kind]['f1']['value'])} | {pct(e12['response']['by_class'][kind]['f1']['value'])} | {pct(final['response']['by_class'][kind]['f1']['value'])} |")
    lines.extend([f"| 宏F1 | {pct(v5['response']['macro_f1'])} | {pct(e12['response']['macro_f1'])} | {pct(final['response']['macro_f1'])} |",'',
        '- 共8268个响应窗口，8184条真实chi/pon/pass入三行四列矩阵，另84条真实其他动作单列。末轮混淆矩阵 [[316,2,196,0],[2,598,141,0],[168,147,6610,4]]。预测other的4条仍保留在真实pass分母中。',
        '- v5→末轮，真实chi被判pass从151增至196，真实pon被判pass从74增至141，真实pass正确从6529增至6610，体现响应更偏pass的取舍。',
        '- 末轮响应宏F1比v5低2.223个百分点；第12轮仅低0.114个百分点。正式规则要求相对A臂，不存在A报告，不能将v5代替A作正式验收。','',
        '| 人类弃牌变体：精确候选 | v5 | 第12轮 | 第40轮 |','|---|---|---|---|'])
    for kind in ['red','ordinary','tsumogiri','tegiri']:
        lines.append(f"| {kind} | {fraction(v5['discard_variants'][kind]['exact'])} | {fraction(e12['discard_variants'][kind]['exact'])} | {fraction(final['discard_variants'][kind]['exact'])} |")
    lines.extend(['','赤牌仅155条，变化按计数描述，不单独推断稳定收益。稀有动作：'])
    for kind in ['daiminkan','ron','tsumo','ankan','kakan','kyushu_kyuhai']:
        lines.append(f"- {kind}: v5 exact={v5['action_counts'][kind]['exact']}/{v5['action_counts'][kind]['human']}；末轮={final['action_counts'][kind]['exact']}/{final['action_counts'][kind]['human']}。")
    lines.extend(['','## 按牌谱聚类配对不确定性','',
        '以63场牌谱为聚类单位，配对重采样5000次，seed=20261030；差值方向为末轮D−v5。','',
        '| 指标 | 差值（百分点） | 游戏聚类95%区间（百分点） |','|---|---:|---:|'])
    for key,result in ci.items():
        lines.append(f"| {key} | {100*result['difference']:.3f} | [{100*result['ci95'][0]:.3f}, {100*result['ci95'][1]:.3f}] |")
    lines.extend(['','这些区间只描述这一对固定权重在该验证集中的游戏间波动，不涵盖训练种子、日期漂移或反复开发选模的不确定性。不是盲测，也不是牌力评估。','',
        '## 下一步的证据优先级','',
        '1. 保留本次失败现场及v5参考权重，维持原有默认模型设置，不把末轮模型作为新默认。',
        '2. 后续版本额外保存最佳主指标与最低NLL的诊断checkpoint，与合格best严格分开，避免仅保留已经退化的末轮。',
        '3. 先完成同预算A/B/C控制或独立预登记的正则化试验，分离容量、新损失和合并规则的贡献。下一轮一次只改一个关键因素。',
        '4. 对保存的末轮模型可另行诊断base/final评分差异；本报告未做额外模型前向。正则化、辅助头约束、数据扩充均是待验证方案，当前曲线不能确定哪一种会奏效。',
        '5. 若改用早停，应作为新协议统一各臂；单纯回到第12轮仍未解决立直召回护栏。','',
        '复现方式：在仓库根目录运行本目录analyze.py。脚本仅CPU读取已有产物和绘图，不加载模型、不训练、不读取test/gold。'])
    (OUT/'analysis.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({'complete':True,'best_epoch':selected['epoch'],'hours':total_seconds/3600,
                      'paired_ci':ci,'error_loss':error_loss,'auxiliary':aux,'sources_unchanged':all(source_checks.values())},indent=2))


if __name__ == '__main__':
    main()
