"""Select already-validated A800 execution tools without editing frozen wrappers."""
import runpy
import sys
from scripts.gsfixer_multimode_reconstruction_20261023.repair_a800_v2.entry import configure
from scripts.gsfixer_multimode_reconstruction_20261023.repair_a800_v1.entry import activate

def main():
    configure();activate()
    module=__package__+'.worker'
    sys.argv=[module]+sys.argv[1:]
    runpy.run_module(module,run_name='__main__')

if __name__=='__main__':main()
