from common import *
def pointer(p):
    p=Path(p);return dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size)

def checked(p):
    f=Path(p['path']);assert f.stat().st_size==p['bytes'] and sha(f)==p['sha256'];return f

