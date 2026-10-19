"""Loading the Panasonic 18650PF test files (Kollmeyer, Mendeley Data wykht8y7tg, CC BY 4.0).

Sign convention used everywhere in this package: current i > 0 is DISCHARGE.
The tester logs discharge as negative, so i = -Current.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.io as sio

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"


@dataclass
class Record:
    name: str
    t: np.ndarray      # s, starts at 0
    v: np.ndarray      # terminal voltage, V
    i: np.ndarray      # current, A, discharge positive
    ah: np.ndarray     # tester Ah counter (discharge negative, as logged)
    wh: np.ndarray     # tester Wh counter
    temp: np.ndarray   # cell case temperature, degC
    tamb: np.ndarray   # chamber temperature, degC

    def __len__(self):
        return len(self.t)

    def slice(self, idx):
        return Record(self.name, self.t[idx] - self.t[idx][0], self.v[idx], self.i[idx], self.ah[idx],
                      self.wh[idx], self.temp[idx], self.tamb[idx])


def load(path) -> Record:
    path = Path(path)
    m = sio.loadmat(path, squeeze_me=True, struct_as_record=False)["meas"]
    t = np.asarray(m.Time, float)
    # a few loggers repeat a timestamp; keep strictly increasing samples
    keep = np.concatenate([[True], np.diff(t) > 0])
    f = lambda a: np.asarray(a, float)[keep]
    return Record(path.stem, f(t) - t[0], f(m.Voltage), -f(m.Current), f(m.Ah), f(m.Wh),
                  f(m.Battery_Temp_degC), f(m.Chamber_Temp_degC))


def find(pattern: str, root: Path = DATA_DIR) -> Path:
    hits = sorted(root.rglob(f"*{pattern}*.mat"))
    if len(hits) != 1:
        raise FileNotFoundError(f"{pattern!r}: {len(hits)} matches under {root}")
    return hits[0]
