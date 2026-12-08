"""Run the admitted A800 reconstruction with defined empty-split reporting."""
from pathlib import Path
import sys
import scale399_reconstruction as native
from scale399_empty_split_adapter import install

if __name__ == '__main__':
    install(native)
    from scale399_case_identity import install as install_case_identity
    install_case_identity(native)
    native.__file__ = str(Path(__file__).resolve())
    raise SystemExit(native.run(*sys.argv[1:]))
