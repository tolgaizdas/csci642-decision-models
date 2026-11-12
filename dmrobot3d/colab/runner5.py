import os, glob, time, subprocess
from IPython.display import clear_output
os.makedirs('/content/out', exist_ok=True)
for f in glob.glob('/content/cmd_*.sh'): os.rename(f, f + '.started')   # already handled by the previous runner
_procs = {}
def _tail(p, n=2500):
    try: return open(p, errors='replace').read()[-n:]
    except Exception as e: return str(e)
_idle_since = time.time()
while True:
    for f in sorted(glob.glob('/content/cmd_*.sh')):
        n = os.path.basename(f)[:-3]
        os.rename(f, f + '.started')
        _procs[n] = subprocess.Popen(['bash', f + '.started'], stdout=open(f'/content/out/{n}.log', 'w'), stderr=subprocess.STDOUT, start_new_session=True, cwd='/content')
    try: gpu = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip()
    except FileNotFoundError: gpu = 'none (CPU), load ' + open('/proc/loadavg').read().split()[0]
    out = [f"{time.strftime('%H:%M:%S')}  GPU: {gpu}"]
    logs = sorted(glob.glob('/content/out/*.log'), key=os.path.getmtime)[-3:]
    for p in logs:
        n = os.path.basename(p)[:-4]; pr = _procs.get(n)
        st = '?' if pr is None else ('running' if pr.poll() is None else f'exit {pr.returncode}')
        out.append(f'===== {n} [{st}]\n{_tail(p, 1500)}')
    exp = sorted(glob.glob('/content/dmrobot3d/logs/*.log'), key=os.path.getmtime)[-1:]
    for p in exp:
        out.append(f'----- newest experiment log: {os.path.basename(p)}\n' + _tail(p, 1500))
    busy = any(pr.poll() is None for pr in _procs.values()) or subprocess.run(['pgrep','-f','closed_loop3d.py|train.sft|ll_rl.py|judge3d.py|gen3d.py|p3_|libero_bc'],capture_output=True).returncode == 0
    if busy: _idle_since = time.time()
    idle_min = (time.time() - _idle_since) / 60
    out.insert(0, f'idle {idle_min:.0f} min (runtime auto-release at 30 min idle)')
    if idle_min > 30:
        from google.colab import runtime
        runtime.unassign()
    clear_output(wait=True)
    print('\n'.join(out), flush=True)
    time.sleep(5)
