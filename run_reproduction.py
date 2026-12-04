"""Run archived paper calculations with separately supplied, authorized inputs.
The selected input directory must contain data/ and results/; no data is bundled.
Results are generated in an isolated workspace, never in the source archive.
"""
import argparse, os, shutil, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
STAGES={
    'verify': [('r5_check_and_figures.py',['--figures','figures_verify']),('r4_verify.py',[]),('segan_s1_verify.py',[]),('segan_s2_verify.py',[]),('segan_s3_verify_lp.py',[]),('segan_s3.py',[]),('segan_s4_verify.py',[]),('segan_s7.py',[]),('segan_s7_repair.py',[]),('segan_s8_summaries.py',[]),('segan_s8_critical_diagnosis.py',[])],
    'incremental': [('segan_s7.py',[]),('segan_s7_repair.py',[]),('segan_s8_summaries.py',[]),('segan_s8_critical_diagnosis.py',[])]}
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--archive',type=Path,required=True,help='Extracted private research archive; source is not changed.');p.add_argument('--work',type=Path,required=True,help='New empty working directory outside the source archive.');p.add_argument('--mode',choices=STAGES,default='verify');a=p.parse_args()
    src=a.archive.resolve();work=a.work.resolve()
    if src==work or src in work.parents or work in src.parents:p.error('Choose a separate workspace, not inside or above the archive.')
    if work.exists() and any(work.iterdir()):p.error('Workspace must be empty.')
    for d in ['data','results']:
        if not (src/d).is_dir():p.error(f'Missing authorized archive directory: {src/d}')
    for name in ['GEFCom2014','Romania','Yulara']:
        if not (src/'data'/f'{name}.csv').is_file():p.error(f'Missing prepared dataset: {name}.csv')
    work.mkdir(parents=True,exist_ok=True)
    for d in ['data','results']:shutil.copytree(src/d,work/d)
    shutil.copytree(ROOT/'code',work/'code',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','PYTHONUNBUFFERED':'1'}
    with (work/'reproduction.log').open('w',encoding='utf-8') as log:
        for script,args in STAGES[a.mode]:
            cmd=[sys.executable,str(work/'code'/script),*args];print('RUN',script,flush=True);log.write(f'\n--- {script} ---\n');log.flush()
            with subprocess.Popen(cmd,cwd=work,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace') as proc:
                for line in proc.stdout:print(line,end='');log.write(line)
                if proc.wait()!=0:raise SystemExit(f'Failed: {script}; see {work/"reproduction.log"}')
    print('Finished. Outputs and logs:',work)
if __name__=='__main__':main()
