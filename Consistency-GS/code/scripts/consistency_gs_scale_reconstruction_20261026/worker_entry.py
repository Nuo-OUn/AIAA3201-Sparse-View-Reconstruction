"""Load additive verified diagnosis, then run the unchanged formal worker."""
import runpy
import signal

# A scheduler/user signal may arrive during imports or initial evaluation,
# before the original runtime installs its boundary-aware handler. Latch it;
# never let the OS default kill a child in that startup window.
pending={signal.SIGUSR1:False,signal.SIGTERM:False}
original_signal=signal.signal
def latch(number,frame):pending[number]=True
for number in pending:original_signal(number,latch)
def install_handler(number,handler):
    previous=original_signal(number,handler)
    if pending.get(number,False) and callable(handler) and handler is not latch:
        pending[number]=False;handler(number,None)
    return previous
signal.signal=install_handler

from . import diagnosis
from .common import *

def verify():
    verify_freeze()

if __name__=='__main__':
    verify();diagnosis.install()
    runpy.run_module('scripts.consistency_gs_scale_reconstruction_20261026.worker',run_name='__main__')
