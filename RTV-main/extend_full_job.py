"""Queue extended training and recurrent TensorRT evaluation after the first pass."""
from pathlib import Path
import msvcrt
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'RTV-main/checkpoints/author_recurrent_v1'


def run(log, script, *args):
    print(time.ctime(), script, *args, flush=True)
    with (OUT / log).open('a') as stream:
        result = subprocess.run([sys.executable, '-u', str(ROOT/'RTV-main'/script), *args],
                                cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        print(time.ctime(), script, 'exit', result.returncode, 'see', log, flush=True)
    return result.returncode


def snapshot(name):
    checkpoint = OUT / (name + '.pth')
    if not checkpoint.exists():
        temporary = checkpoint.with_suffix('.copy')
        shutil.copyfile(OUT/'latest_net_G.pth', temporary)
        temporary.replace(checkpoint)
    return str(checkpoint)


def main():
    with (OUT/'job.lock').open('a+b') as lock:
        print('Waiting for the first-pass supervisor to release the GPU', flush=True)
        while True:
            lock.seek(0)
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                time.sleep(10)
            else:
                break
        first = snapshot('recurrent-first-pass')
        run('tensorrt-first.log', 'benchmark_trt_recurrent.py', '--checkpoint', first)
        if run('train.log', 'train_full.py', '--steps', '1200', '--epochs', '5'):
            raise RuntimeError('Extended training failed. Check train.log.')
        final = snapshot('recurrent-five-pass')
        run('evaluation-five-pass.log', 'benchmark_recurrent.py')
        if run('tensorrt-five-pass.log', 'benchmark_trt_recurrent.py', '--checkpoint', final):
            raise RuntimeError('TensorRT validation failed. Check tensorrt-five-pass.log.')
        print(time.ctime(), 'Extended training and benchmark complete', flush=True)


if __name__ == '__main__':
    with (OUT/'extended.lock').open('a+b') as launcher_lock:
        launcher_lock.seek(0)
        msvcrt.locking(launcher_lock.fileno(), msvcrt.LK_NBLCK, 1)
        main()
