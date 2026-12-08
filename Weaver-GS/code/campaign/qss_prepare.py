from pathlib import Path
import os
from common import ROOT,RUN as BASE
RUN=BASE
DINO_REV='7764ea0f912e53c92e82eb78a2a1631e92725fc8'
DINO=Path(os.environ.get('WEAVER_DINO_WEIGHTS','external/dinov2-weights'))
DINO_CODE=Path(os.environ.get('WEAVER_DINO_CODE','external/dinov2'))
