"""70-field binary layout, cost identities, export, and legacy compatibility."""
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from nekstat.export import _EXPORT_FIELDS, export_drag_decomposition, save_Re200k
from nekstat.read_intfld import read_data_profiles, read_fields
from nekstat.result import Result
from test_bewley import write_fixture


NAMES = ("act_cost_p_bewley", "act_cost_k_bewley",
         "act_cost_p_hasegawa", "act_cost_k_hasegawa")


class NES70Tests(unittest.TestCase):
    def test_four_scalar_fields_and_derivative_offsets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            legacy, dual = root / "legacy", root / "dual"
            legacy.mkdir()
            dual.mkdir()
            mesh, _, _ = write_fixture(legacy, 66)
            write_fixture(dual, 70)
            costs = np.arange(48, dtype=float).reshape(4, 12) - 0.5
            # Replace the last four STS records, leaving D1..D68 in place.
            with (dual / "ZSTAT/int_fld").open("r+b") as f:
                for _ in range(2 + 66):
                    size = struct.unpack("<i", f.read(4))[0]
                    f.seek(size + 4, 1)
                for cost in costs:
                    size = struct.unpack("<i", f.read(4))[0]
                    self.assertEqual(size, cost.nbytes)
                    f.write(cost.astype("<f8").tobytes())
                    f.seek(4, 1)
            fields, derivs, header, _, _ = read_fields(dual, mesh["x_pts"])
            self.assertEqual(header["nstat"], 70)
            np.testing.assert_array_equal(derivs[1], 17.0)
            for i, cost in enumerate(costs, 67):
                np.testing.assert_array_equal(fields[i].T.ravel(), cost)
            for long in (0, 1):
                old = read_data_profiles(legacy, mesh, long=long)
                new = read_data_profiles(dual, mesh, long=long)
                for old_side, new_side in zip(old, new):
                    for previous, current in zip(old_side, new_side):
                        for name in previous:
                            np.testing.assert_allclose(current[name], previous[name])
                        self.assertNotIn("act_cost_p", current)
                for i, name in enumerate(NAMES):
                    # Negative interpolation samples must not be clipped again.
                    np.testing.assert_array_equal(new[0][0][name].ravel(), costs[i, :3])
                    np.testing.assert_array_equal(new[1][1][name].ravel(), costs[i, 6:9])

    def test_mat_roundtrip_and_incomplete_or_mixed_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            profiles = []
            for i in range(3):
                profile = {key: 1.0 for _, key in _EXPORT_FIELDS}
                for j, name in enumerate(NAMES):
                    profile[name] = np.array([i + j, i + j + .5])
                profiles.append(profile)
            records = export_drag_decomposition(profiles, 0, 2)
            path = Path(tmp) / "dual.mat"
            save_Re200k(records, records, path)
            result = Result.load(path)
            for j, name in enumerate(NAMES):
                np.testing.assert_array_equal(result.prof("ss", 1, name), [1+j, 1.5+j])
            del records[0][NAMES[-1]]
            with self.assertRaisesRegex(ValueError, "all four costs"):
                Result.from_refs(records, records)
            records[0][NAMES[-1]] = 1.0
            records[0]["act_cost_p"] = records[0]["act_cost_k"] = 1.0
            with self.assertRaisesRegex(ValueError, "all four costs"):
                Result.from_refs(records, records)


if __name__ == "__main__":
    unittest.main()
