"""Generate evidence-linked engineering report and verify protected originals."""
import difflib
import json
from pathlib import Path

from audit_v4_repair import sha256

OUT = Path('v4_repair')


def read(name):
    return json.loads((OUT/name).read_text('utf-8'))


def main():
    before = read('integrity_before.json')
    after = {name: sha256(name) if Path(name).is_file() else None for name in before}
    changed = [name for name in before if before[name] != after[name]]
    integrity = {'protected_files': len(before), 'mismatches': changed, 'all_unchanged': not changed,
                 'coverage': 'all pre-existing .pth; tenhou_data_v2 files; historical v4 JSON; original run directory files',
                 'no_v5_directory': not any(Path('.').glob('tenhou_imitation_v5*'))}
    (OUT/'integrity_after.json').write_text(json.dumps(integrity, indent=2), 'utf-8')
    if changed:
        raise ValueError(f'Protected originals changed: {changed}')
    inventory = read('inventory.json')
    profile = read('profile_before.json')
    traversal = read('traversal_benchmark.json')
    confirm = read('step_benchmark_confirm.json')
    steps = read('step_benchmark.json')
    equivalence = read('equivalence.json')
    updates = read('real_update_equivalence.json')
    testlog = (OUT/'tests_verified.log').read_text('utf-8', errors='replace')
    if 'Ran 39 tests' not in testlog or not testlog.strip().endswith('OK'):
        raise ValueError('Final tests not confirmed')
    old = traversal['summary']['legacy']['median_seconds']
    new = traversal['summary']['array_cache_disabled']['median_seconds']
    lines = ['# v4 评估修复与数据管线实测', '', '日期：2026-10-22。未启动 v5，未重训 v4，未新增对局。', '',
             '## 环境与范围', '',
             f'Python {inventory["python"].split()[0]}；PyTorch {inventory["torch"]}；NumPy {inventory["numpy"]}；'
             f'{inventory["gpu"]["name"]}，可见显存 {inventory["gpu"]["total_memory"]/1024**3:.2f} GiB。计时使用 10 个 CPU 线程。',
             f'系统物理内存 {inventory["memory"]["physical_total_bytes"]/1024**3:.2f} GiB，开始时可用 '
             f'{inventory["memory"]["physical_available_bytes"]/1024**3:.2f} GiB。原文 4 GB 显存不能代替本次实际设备查询。',
             '工作目录没有 Git 仓库元数据，采用原始源码备份、统一差异文件和哈希检查保留可审阅证据。',
             '依赖未安装或升级。Python launcher 的 `py -3.12` 在沙箱内未发现安装，实际使用已安装的 `python`，具体路径见 [inventory.json](inventory.json)。', '',
             '## 先测量，再优化', '',
             f'旧实现前 64 场，共 {profile["samples"]} 样本，分段剖析 {profile["seconds"]:.4f} 秒：', '',
             '| 阶段 | 秒 |', '|---|---:|']
    for name, seconds in profile['stages_seconds'].items():
        lines.append(f'| {name} | {seconds:.4f} |')
    lines += ['', '上述是未含模型计算的分段测量，不能将训练总时间全部归因于 I/O。该次剖析未做全局牌谱 shuffle，与全库吞吐实验分开解释。',
              f'逐个 ZIP 元数据测得全训练库 NPY 数组及头部展开体积 {traversal["raw_array_npy_bytes_including_headers"]:,} bytes '
              f'（{traversal["raw_array_npy_bytes_including_headers"]/1024**3:.3f} GiB），高于当前空闲内存；未整库预载。', '',
              '实现选择：保留八场分组与原 RNG 消耗顺序，批次内按来源数组向量化 gather/padding，避免逐样本 Encoded 对象；增加可关闭的进程内有界 LRU 原数组缓存。',
              '缓存键含根目录、编码版本、文件身份和预期 shard 哈希，未命中时核验内容哈希与字段；无磁盘缓存。预算 0 禁用，`clear()` 清空。训练默认仍为 legacy、缓存 0，array 是显式可选项，避免 CPU 上未证明收益就改变默认。',
              '训练实现把类别权重提前放到设备，把轮内指标累积留在设备，到轮末才取标量，减少每批同步。增强仍在 CPU，损失、梯度裁剪与调度公式未变。未引入多进程、pinned memory 或异步预取，避免无证据叠加机制。', '',
              '## 完整训练 split 组批吞吐（三次实测，不更新模型）', '',
              '| 实现 | 三次秒数 | 中位秒数 | samples/s（按中位） |', '|---|---|---:|---:|']
    for name, rows in traversal['full_train'].items():
        median = traversal['summary'][name]['median_seconds']
        lines.append(f'| {name} | '+', '.join(f'{r["seconds"]:.4f}' for r in rows)+f' | {median:.4f} | {1174080/median:.0f} |')
    lines += ['', f'每次均处理 1,174,080 样本、4,700 批。中位耗时减少 {(1-new/old)*100:.2f}%，吞吐为 {old/new:.3f} 倍。'
              '交替运行次序；均包含真实 shard 读取解压、校验（array）、shuffle 与组批，不含模型、增强或 GPU 传输。OS 文件缓存不可控，未声称磁盘冷启动。',
              '有界缓存仅在装得下的 64 场子集上验证首次构建与后续复用：', '',
              '| 应用缓存遍历 | 秒 |', '|---|---:|']
    for i, row in enumerate(traversal['bounded_cache_64_match_subset']):
        lines.append(f'| {i+1} | {row["seconds"]:.4f} |')
    lines += ['', f'预算 128 MiB，保留 {traversal["cache"]["retained_bytes"]/1024**2:.2f} MiB，'
              f'{traversal["cache"]["hits"]} 次命中/{traversal["cache"]["misses"]} 次未命中。首次遍历包含构建，缓存收益不外推到装不下的全库。', '',
              '## 临时短步骤基准', '',
              '均从 B 的现有权重复制，AdamW、类别权重、增强、batch 和样本一致；每次计时 20 步、4,971 样本，三次重复；每次先做三次前向/反向预热，不更新权重，运行次序交替。',
              '初次探索测量有 GPU 初始化异常值，原始结果保留在 [step_benchmark.json](step_benchmark.json)，主结论采用预热复核 [step_benchmark_confirm.json](step_benchmark_confirm.json)。', '',
              '| 设备 | 实现 | 中位秒/20步 | 最小～最大秒 |', '|---|---|---:|---|']
    for device, implementations in confirm['devices'].items():
        for name, row in implementations.items():
            lo, hi = row['range_seconds']
            lines.append(f'| {device} | {name} | {row["median_seconds"]:.6f} | {lo:.6f}～{hi:.6f} |')
    gpu = confirm['devices']['cuda']
    cpu = confirm['devices']['cpu']
    lines += ['', f'GPU 短步骤中位耗时减少 {(1-gpu["array"]["median_seconds"]/gpu["legacy"]["median_seconds"])*100:.2f}%；'
              f'CPU 的 array 中位耗时反而增加 {(cpu["array"]["median_seconds"]/cpu["legacy"]["median_seconds"]-1)*100:.2f}%，未证明 CPU 训练加速。短测区间有重叠，不能当作完整训练轮次提速承诺。',
              '旧实现权重设备常量在计时前准备，比较未夸大每批权重拷贝节省；新旧均包含首次 AdamW 状态建立。未进行完整训练轮次，未提供个位数秒整轮预测。', '',
              '隔离分段剖析：每段前后显式 CUDA 同步，各 12 步，不代表正常异步重叠吞吐；不与端到端时间混加。指标同步段对两者均用旧同步写法测量其代价。', '',
              '| 设备/实现 | 等批 | 增强 | 传输 | 前向+反向+更新 | 指标同步 |', '|---|---:|---:|---:|---:|---:|']
    for device, implementations in steps['devices'].items():
        for name, row in implementations.items():
            p = row['profile_12_steps_seconds']
            lines.append(f'| {device}/{name} | '+ ' | '.join(f'{p[k]:.6f}' for k in ('batch_wait', 'augmentation', 'transfer', 'update', 'metrics'))+' |')
    lines += ['', '## 内存', '',
              'CPU 内存为 Windows 工作集：峰值是同一进程生命周期内的累计峰值，不能解释为各实现独立峰值；当前工作集逐次记录。CUDA 数字为每次重置后 PyTorch 峰值 allocated，非整卡使用量。', '',
              '| 阶段 | 工作集峰值 MiB | CUDA allocated 峰值 MiB |', '|---|---:|---:|']
    peak = max(r['process_memory']['peak_working_set_bytes_process_lifetime']
               for rows in traversal['full_train'].values() for r in rows)
    lines.append(f'| 全库遍历进程 | {peak/1024**2:.2f} | 0 |')
    for device, implementations in confirm['devices'].items():
        for name, row in implementations.items():
            peak = max(r['process_memory']['peak_working_set_bytes_process_lifetime'] for r in row['runs'])
            cuda = max(r['peak_cuda_allocated_bytes'] for r in row['runs'])
            lines.append(f'| 短测 {device}/{name} | {peak/1024**2:.2f} | {cuda/1024**2:.2f} |')
    lines += ['', '## 正确性、失败与限制', '',
              f'- 完整训练库 {equivalence["full_train_samples"]:,} 样本、{equivalence["batches"]:,} 批的旧新 Tensor、顺序、label、mask、增强与 RNG 完全一致。',
              '- CPU/GPU 完整验证集 support、predicted、精确命中率一致；损失绝对容差预先声明为 1e-6，结果见 [equivalence.json](equivalence.json)。',
              '- CPU/GPU 上真实 B 模型各三步：loss、梯度和更新后参数逐项完全相同（容差 0），见 [real_update_equivalence.json](real_update_equivalence.json)。',
              '- 39 项最终相关测试全部通过，0 失败、0 跳过，见 [tests_verified.log](tests_verified.log)。覆盖正常、末批/单样本/大候选数、空 split、坏文件/索引/offset、重复身份、缓存失效及预测来源/标签/候选错配。',
              '- 首次测试运行因系统临时目录权限和一个未真正改变输入的测试样例失败；已改为工作区临时目录并修正样例，保留 [初始失败日志](tests_initial.log)。',
              '- 语法编译检查通过；训练入口仅执行 --help 与非法参数的提前拒绝检查，未启动训练循环。',
              '- 7 项 CLI 帮助/拒绝路径检查通过：非法训练参数不建输出目录、预测必须指定 split、非法重复次数报错、已有基准结果在开始更新前拒绝重复执行，见 [cli_checks.json](cli_checks.json)。',
              f'- 临时基准加更新检查累计每管线/设备 {updates["cumulative_with_benchmarks"]} 次优化步骤，低于 200；不保存模型、不选权。另有小型合成单元测试，均不保存训练成果。',
              f'- 完整性核验 {integrity["protected_files"]} 个已有文件，差异 {len(changed)}；所有原始权重、数据、历史结果保持不变，见 [integrity_after.json](integrity_after.json)。',
              '- 单训练种子、单日期验证/测试、无玩家隔离的局限仍存在。此工程修复不增加新的泛化证据。', '',
              '## 文件与复现', '',
              '主要实现：../tenhou_pipeline.py、../v4_statistics.py、../compare_runs.py、../dump_predictions.py、../train_tenhou_imitation.py。',
              '源码修改统一差异见 [source_changes.diff](source_changes.diff)，新增脚本见 [source_manifest.json](source_manifest.json)。',
              '依赖与安全复现命令见 [REPRODUCE.md](REPRODUCE.md)。本次未启动 v5 训练。', '']
    (OUT/'PIPELINE_REPORT.md').write_text('\n'.join(lines), 'utf-8')
    sources = ['tenhou_pipeline.py', 'v4_statistics.py', 'compare_runs.py', 'dump_predictions.py',
               'train_tenhou_imitation.py', 'tests/test_v4_repair.py', 'audit_v4_repair.py',
               'repair_v4_report.py', 'finalize_v4_predictions.py', 'benchmark_tenhou_pipeline.py',
               'benchmark_tenhou_confirm.py', 'verify_tenhou_updates.py', 'finalize_v4_repair.py', 'check_v4_cli.py']
    (OUT/'source_manifest.json').write_text(json.dumps({p: sha256(p) for p in sources}, indent=2), 'utf-8')
    diff = []
    for name in ('train_tenhou_imitation.py', 'compare_runs.py', 'dump_predictions.py',
                 'V4_RESULTS.md', 'TRAINING_PLAN_v4.md', 'RUNBOOK_V4.md'):
        diff.extend(difflib.unified_diff((OUT/'original_sources'/name).read_text('utf-8').splitlines(True),
                                         Path(name).read_text('utf-8').splitlines(True),
                                         fromfile='original/'+name, tofile='current/'+name))
    (OUT/'source_changes.diff').write_text(''.join(diff), 'utf-8')
    print(json.dumps(integrity), flush=True)


if __name__ == '__main__':
    main()
