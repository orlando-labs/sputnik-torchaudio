"""Checks for the optional benchmark's integrity gates."""
from pathlib import Path
import tempfile
import unittest
import compare

class IntegrityTests(unittest.TestCase):
    def sample(self):
        return dict(meta=dict(threads=1, interop_threads=1, device="cpu"),
                    rows=[dict(id="a", seconds=[0.1, 0.2], iterations=2, shape=[2], elements=2)],
                    done=dict(worker_seconds=1))

    def test_missing_duplicate_and_bad_duration_are_rejected(self):
        config = dict(threads=1, cases=[dict(id="a", iterations=2)])
        compare.validate(self.sample(), config, 2)
        for mutate in (lambda s: s["rows"].append(s["rows"][0]), lambda s: s["rows"].clear(),
                       lambda s: s["rows"][0]["seconds"].__setitem__(0, float("nan")),
                       lambda s: s["meta"].__setitem__("threads", 4)):
            sample = self.sample()
            mutate(sample)
            with self.assertRaises(ValueError):
                compare.validate(sample, config, 2)

    def test_full_artifact_detects_equal_checksum_permutation(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as temporary:
            samples = []
            for lane, values in (("python", [1.0, 2.0]), ("vm", [2.0, 1.0]), ("native", [1.0, 2.0])):
                path = Path(temporary) / lane
                np.asarray(values, dtype="<f8").tofile(path)
                samples.append(dict(lane=lane, rows=[dict(id="a", artifact=str(path), shape=[2], dtype="float32", elements=2)]))
            results = compare.check_artifacts(samples, [dict(id="a", atol=1e-6, rtol=1e-6)])
            self.assertFalse(results[0]["passed"])
            self.assertTrue(results[1]["passed"])

    def test_integer_validation_is_exact_even_with_float_tolerance(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as temporary:
            samples = []
            for lane, value in (("python", 128), ("vm", 129), ("native", 128)):
                path = Path(temporary) / lane
                np.asarray([value], dtype="<f8").tofile(path)
                samples.append(dict(lane=lane, rows=[dict(id="mu", artifact=str(path), shape=[1], dtype="int64", elements=1)]))
            results = compare.check_artifacts(samples, [dict(id="mu", atol=100, rtol=100)])
            self.assertFalse(results[0]["passed"])
            self.assertEqual(results[0]["bad_elements"], 1)

    def test_empty_vad_output_is_validated_without_reduction_error(self):
        sample=self.sample()
        sample['rows'][0].update(shape=[1,0],elements=0)
        compare.validate(sample,dict(threads=1,cases=[dict(id='a',iterations=2)]),2)
        sample['rows'][0].update(shape=[-1,-1],elements=1)
        with self.assertRaises(ValueError):
            compare.validate(sample,dict(threads=1,cases=[dict(id='a',iterations=2)]),2)
        with tempfile.TemporaryDirectory() as temporary:
            samples=[]
            for lane in compare.LANES:
                path=Path(temporary)/lane
                path.write_bytes(b"")
                samples.append(dict(lane=lane,rows=[dict(id="vad",artifact=str(path),shape=[1,0],dtype="float32",elements=0)]))
            results=compare.check_artifacts(samples,[dict(id="vad",atol=1e-6,rtol=1e-6)])
            self.assertTrue(all(row["passed"] and row["max_abs"]==0 for row in results))

    def test_smoke_matrix_keeps_short_pipeline_valid(self):
        with tempfile.TemporaryDirectory() as temporary:
            cases = compare.matrix(Path(temporary) / "fixtures", smoke=True)
            self.assertEqual(len({s["id"] for s in cases}), len(cases))
            for spec in cases:
                if spec["op"] in ("pipeline", "feature_plan", "end_to_end"):
                    frames = (spec["shape"][-1] * 16000 + spec["rate"] - 1) // spec["rate"]
                    self.assertGreater(frames, spec["fft"] // 2)

    def test_duplicate_metadata_cannot_replace_configuration(self):
        with self.assertRaises(ValueError):
            compare.parse_worker('AUDIO_META {}\nAUDIO_META {}\n')

    def test_failed_equivalence_never_produces_speed_ratio(self):
        samples = [dict(lane=lane, rows=[dict(id="a", seconds=[1.0], first_seconds=1.0,
                                            setup_seconds=1.0)]) for lane in compare.LANES]
        result = compare.summarize(samples, [dict(id="a")], [dict(id="a", lane="vm", passed=False)])
        self.assertIsNone(result["a"]["vm"]["time_ratio_to_python"])
        self.assertEqual(result["a"]["native"]["time_ratio_to_python"], 1.0)

if __name__ == "__main__":
    unittest.main()
