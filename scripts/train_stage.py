"""Resume only the same fixed-budget run; the adapter validates its fingerprint."""
import subprocess
import sys
from pathlib import Path

if __name__ == '__main__':
    args = sys.argv[1:]
    output = Path(args[args.index('--output') + 1])
    if (output / 'checkpoints/latest.pth').exists():
        args.append('--resume')
    subprocess.run([sys.executable, '-u', '-m', 'p4.train', *args], check=True)
