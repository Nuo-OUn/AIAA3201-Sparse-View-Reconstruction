"""Interactive login helper. Secret goes to SSH stdin, never command arguments/logs."""
import getpass
import subprocess

HOST = 'hyan904@hpc2login.hpc.hkust-gz.edu.cn'
REMOTE = '''cd /hpc2hdd/home/hyan904/project/Project_4 && HF_HOME=/hpc2ssd/JH_DATA/spooler/hyan904/Project_4/.cache/huggingface envs/part1/bin/python -c 'import sys,os; from huggingface_hub import login; token=sys.stdin.read().strip(); login(token=token,add_to_git_credential=False); from huggingface_hub.constants import HF_TOKEN_PATH; os.chmod(HF_TOKEN_PATH,0o600); print("HPC Hugging Face login succeeded.")' '''

if __name__ == '__main__':
    print('Create/copy a READ token at https://huggingface.co/settings/tokens')
    print('Paste here only. Input is hidden; do not send the token in chat.')
    token = getpass.getpass('Hugging Face token: ').strip()
    if not token.startswith('hf_') or len(token) < 10:
        raise SystemExit('Invalid token format; nothing sent.')
    result = subprocess.run(['ssh', '-o', 'BatchMode=yes', HOST, REMOTE],
                            input=token, text=True, capture_output=True)
    token = ''
    if result.returncode:
        print('Login failed. Check that the environment is ready and the HPC can reach huggingface.co.')
        print('Credentials and remote response are intentionally not printed.')
    else:
        print('HPC login completed. VGGT-Omega still needs model-page access approval.')
    input('Press Enter to close.')
    raise SystemExit(result.returncode)
