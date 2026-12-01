from contextlib import contextmanager
import sys


@contextmanager
def measurement_lease(state):
    if state is None:
        yield
        return
    sys.path.insert(0, str(state.resolve().parents[2]/"tools"))
    from experiment_queue import slot
    with slot(state):
        yield
