"""Sample frame occurrences in their original order and select the target for each visit."""
from policy import select_row


def paired_class(parent, arm):
    class Paired(parent):
        def clear(self):
            super().clear()
            self.visits = {}

        def __next__(self):
            row = super().__next__()
            camera = row['camera_id']
            visit = self.visits.get(camera, 0)
            self.visits[camera] = visit + 1
            result = select_row(row, arm, visit)
            result['slot_id'] = row['slot_id']
            return result

        def state_dict(self, include_data=True):
            state = super().state_dict(include_data)
            state['mode_visits'] = self.visits.copy()
            return state

        def load_state_dict(self, state):
            super().load_state_dict(state)
            self.visits = dict(state['mode_visits'])

    return Paired


def slot_id(round_index, clip, index):
    return f'r{round_index}_c{clip}_f{index:02d}'
