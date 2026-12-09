"""Check the 68-field extension through binary decoding and MAT export."""

import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from nekstat.export import _EXPORT_FIELDS, export_drag_decomposition, save_Re200k
from nekstat.read_intfld import read_data_profiles, read_fields
from nekstat.result import Result


def write_fixture(root, nstat):
    """Fortran sequential records, with two profiles per side and three y's."""
    mesh = {
        "x_pts": np.repeat([0.0, 0.5, 0.5, -1.0], 3),
        "y_pts": np.array([0, .1, .2, .05, .15, .25,
                           -.05, -.15, -.25, 0, .1, .2]),
        "alphau": np.array([.2, .4]),
        "alphal": np.array([-.2, -.4]),
        "xc": np.array([0, .5]),
    }
    stats = np.zeros((nstat, 12))
    stats[0] = 1.0
    stats[3] = 2.0
    stats[4:7] = 2.0
    stats[7] = 5.0
    pressure = np.arange(12, dtype=float) - 1.0
    kinetic = 0.125 + np.arange(12, dtype=float) / 8.0
    if nstat == 68:
        stats[66], stats[67] = pressure, kinetic
    derivs = np.zeros((68, 12))
    derivs[0] = 17.0  # Detect a shifted derivative block after extra statistics.
    folder = root / "ZSTAT"
    folder.mkdir()
    with (folder / "int_fld").open("wb") as f:
        def record(payload):
            marker = struct.pack("<i", len(payload))
            f.write(marker + payload + marker)

        record(b"Synthetic wing statistics")
        record(struct.pack("<4d8i4didi",
                           200000., 5.2, 2., .2, 1, 1, 1, 11, 11, 0,
                           nstat, 68, 0., 1., 1., .01, 100, 1., 12))
        for field in np.concatenate((stats, derivs)):
            record(np.asarray(field, dtype="<f8").tobytes())
    return mesh, pressure, kinetic


class BewleyTests(unittest.TestCase):
    def test_binary_offsets_scalar_mapping_and_legacy_compatibility(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            legacy = root / "legacy"
            extended = root / "bewley"
            legacy.mkdir()
            extended.mkdir()
            mesh, _, _ = write_fixture(legacy, 66)
            _, pressure, kinetic = write_fixture(extended, 68)
            F, D, header, _, _ = read_fields(extended, mesh["x_pts"])
            self.assertEqual(header["nstat"], 68)
            np.testing.assert_array_equal(D[1], 17.0)
            np.testing.assert_array_equal(F[67].T.ravel(), pressure)
            for long in (0, 1):
                old = read_data_profiles(legacy, mesh, long=long)
                new = read_data_profiles(extended, mesh, long=long)
                for old_side, new_side in zip(old, new):
                    for previous, current in zip(old_side, new_side):
                        self.assertNotIn("act_cost_p", previous)
                        for key in previous:
                            np.testing.assert_allclose(current[key], previous[key])
                # Includes a negative interpolation sample: preserve it as read.
                np.testing.assert_array_equal(new[0][0]["act_cost_p"].ravel(),
                                              pressure[:3])
                np.testing.assert_array_equal(new[1][1]["act_cost_k"].ravel(),
                                              kinetic[6:9])

    def test_optional_costs_survive_export_and_mat_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "result.mat"
            for extended in (False, True):
                profiles = []
                for i in range(3):
                    profile = {key: 1.0 for _, key in _EXPORT_FIELDS}
                    if extended:
                        profile["act_cost_p"] = np.array([i + .2, i + .4])
                        profile["act_cost_k"] = np.array([i + .1, i + .3])
                    profiles.append(profile)
                records = export_drag_decomposition(profiles, 0, 2)
                in_memory = Result.from_refs(records, records)
                save_Re200k(records, records, path)
                loaded = Result.load(path)
                self.assertEqual(loaded.fields(), in_memory.fields())
                self.assertEqual("act_cost_p" in loaded.fields(), extended)
                if extended:
                    np.testing.assert_array_equal(
                        loaded.prof("ss", 1, "act_cost_p"), [1.2, 1.4])
                    np.testing.assert_array_equal(
                        loaded.prof("ps", 0, "act_cost_k"), [.1, .3])

    def test_partial_cost_schema_is_rejected(self):
        records = [{name: 1.0 for name, _ in _EXPORT_FIELDS}]
        records[0]["act_cost_p"] = 1.0
        with self.assertRaisesRegex(ValueError, "Both actuator costs"):
            Result.from_refs(records, records)


if __name__ == "__main__":
    unittest.main()
