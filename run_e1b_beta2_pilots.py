"""Run beta 2 pilot arms sequentially, stop on any failure."""
import json, subprocess, sys
from pathlib import Path
from datetime import datetime

root=Path(__file__).resolve().parent
logdir=root/'rl_runs'/'e1b_beta2_pilot_launcher_v1'
logdir.mkdir(exist_ok=True)
status=logdir/'status.json'
for arm in ('E4','E5'):
    target=root/'rl_runs'/f'e1b_mixed_beta2_v1_{arm}_2600000000'
    print(f'Start {arm} {datetime.now().isoformat()}',flush=True)
    status.write_text(json.dumps(dict(arm=arm,state='running',time=datetime.now().isoformat())))
    with (logdir/f'{arm}.log').open('a',encoding='utf8') as log:
        process=subprocess.run([sys.executable,'-u','-B',str(root/'train_e1b_gate_beta2.py'),'pilot','--arm',arm],
                               cwd=root,stdout=log,stderr=subprocess.STDOUT)
    if process.returncode or not (target/'policy_0010.pt').is_file():
        status.write_text(json.dumps(dict(arm=arm,state='failed',returncode=process.returncode)))
        raise SystemExit(process.returncode or 1)
    print(f'Completed {arm}',flush=True)
status.write_text(json.dumps(dict(state='completed',arms=['E4','E5'])))
