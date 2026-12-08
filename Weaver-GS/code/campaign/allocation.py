import os,time,math
def remaining_seconds():
    assert os.environ.get('SLURM_JOB_ID')
    deadline=float(os.environ['MEDIUM32_ALLOCATION_DEADLINE']);duration=int(os.environ['MEDIUM32_ALLOCATION_SECONDS'])
    assert math.isfinite(deadline) and 900<=duration<=14*24*3600
    left=deadline-time.monotonic();assert left<=duration
    return max(0,left)
