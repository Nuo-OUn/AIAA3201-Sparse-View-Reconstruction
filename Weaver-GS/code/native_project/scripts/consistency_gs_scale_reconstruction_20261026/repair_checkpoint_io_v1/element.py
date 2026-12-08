from .. import control
from .common import verify_repair

if __name__ == '__main__':
    verify_repair()
    original = control.subprocess.Popen

    def spawn(command, *args, **kwargs):
        command = list(command)
        target = 'scripts.consistency_gs_scale_reconstruction_20261026.worker'
        if target in command:
            command[command.index(target)] = __package__ + '.worker_entry'
        return original(command, *args, **kwargs)

    control.subprocess.Popen = spawn
    raise SystemExit(control.element())
