import json
import re
from pathlib import Path

ERROR = re.compile(r'^Checkpoint exceeded reserved exit margin: ([0-9]+\.[0-9]+)s$')


def eligible(error, reason, iteration):
    return (type(error) is RuntimeError and ERROR.fullmatch(str(error)) is not None
            and reason == 'periodic_training' and iteration % 1000 == 0
            and 7000 < iteration < 30000 and iteration not in (17000, 27000))


def validate_publication(runtime, previous, checked):
    """A timing failure is recoverable only after a new atomic commit exists."""
    pointer = json.loads((runtime.root / 'latest_checkpoint.json').read_text())
    assert pointer == runtime.latest and pointer != previous
    path = checked(pointer)
    path.resolve().relative_to((runtime.root / 'checkpoints').resolve())
    expected = 'checkpoint_%06d_iter%06d.pt' % (
        runtime.state['checkpoint_serial'], runtime.state['iteration'])
    assert path.name == expected
    return pointer


def install(runner, checked, write):
    original = runner.Continuation.save

    def save(self, reason):
        previous = self.latest
        try:
            return original(self, reason)
        except RuntimeError as error:
            if not eligible(error, reason, self.state['iteration']):
                raise
            pointer = validate_publication(self, previous, checked)
            # Do not continue training or enlarge the safety threshold. The
            # completed snapshot is handed to a new allocation for restoration.
            write(self.root / 'slow_checkpoint_exits' / (Path(pointer['path']).stem + '.json'), {
                'status': 'VERIFIED_CHECKPOINT_STOP', 'reason': reason,
                'original_error': str(error), 'checkpoint': pointer,
                'iteration': self.state['iteration'],
                'original_margin_seconds': self.options.checkpoint_margin_seconds,
                'threshold_unchanged': True, 'no_further_optimizer_updates': True})
            self.status('SEGMENT_COMPLETE', reason='verified_slow_checkpoint_stop')
            raise runner.SegmentComplete('verified_slow_checkpoint_stop') from error

    runner.Continuation.save = save
