"""Build a private local runtime outside the source tree."""
import os,sys,shutil,subprocess
from pathlib import Path
src=Path(__file__).resolve().parent
base=Path(os.getenv('FORME_HOME',src.parent)).resolve()
run=base/'.forme-local'
studio_url='http://127.0.0.1:8796/'
def studio_running():
    from urllib.request import build_opener,ProxyHandler
    try:
        with build_opener(ProxyHandler({})).open(studio_url,timeout=1) as response:
            return b'<title>Forme' in response.read(4096) and 'text/html' in response.headers.get('Content-Type','')
    except OSError:
        return False

if '--studio' in sys.argv and studio_running():
    import webbrowser
    print('Opening the running Garment Studio at',studio_url)
    webbrowser.open(studio_url)
    raise SystemExit(0)
if src in run.parents or base==src:raise SystemExit('Set FORME_HOME to the original project folder outside the repository.')
python=base/'.rtv/Scripts/python.exe'
if not python.exists():raise SystemExit('Set FORME_HOME to the prepared Windows installation. See README.md.')
for folder in ('RTV-main','showroom','tools'):
    skip=['__pycache__','*.pyc','checkpoints','models','rtv_ckpts','assets','pose','products']
    if folder=='showroom':skip.append('data')
    shutil.copytree(src/folder,run/folder,dirs_exist_ok=True,ignore=shutil.ignore_patterns(*skip))
for rel in ['.rtv','training-data','RTV-main/assets','RTV-main/models','RTV-main/checkpoints','RTV-main/rtv_ckpts','showroom/static/pose','showroom/static/products','showroom/data']:
    link=run/rel
    if not link.exists() and (base/rel).is_dir():
        subprocess.run(['cmd.exe','/d','/c','mklink','/J',str(link),str(base/rel)],check=True)
shutil.copyfile(base/'RTV-main/SMPL/model.pkl',run/'RTV-main/SMPL/model.pkl')
(run/'tmp').mkdir(exist_ok=True)
os.chdir(run)
os.environ.update(SHOWROOM_PORT='8827',SHOWROOM_TLS_PORT='8828',SHOWROOM_STUDENT='1')
if '--studio' in sys.argv:
    import time,webbrowser
    server=subprocess.Popen([sys.executable,'showroom/studio.py'])
    for _ in range(40):
        if studio_running():
            webbrowser.open(studio_url)
            break
        if server.poll() is not None:break
        time.sleep(.25)
    raise SystemExit(server.wait())
if '--check' in sys.argv:
    os.environ.pop('SHOWROOM_STUDENT',None)
    for test in ('test_imports','test_student','test_photo'):
        subprocess.run([sys.executable,'showroom/'+test+'.py'],check=True)
    raise SystemExit(0)
if '--replay' in sys.argv or '--camera-check' in sys.argv:
    os.environ['PYTHONPATH']=str(base/'.rtv/packages')
    if '--camera-check' in sys.argv:
        raise SystemExit(subprocess.call([python,'-u','RTV-main/native_mirror.py','--fast',*sys.argv[1:]]))
    raise SystemExit(subprocess.call([python,'-u','RTV-main/replay_public.py',*sys.argv[2:]]))
subprocess.run(['cmd.exe','/d','/c','showroom\\Start-Native.cmd'],check=True)
