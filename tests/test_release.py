import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from rgdepth.data import ReadOnlyScenes
from rgdepth.train_cgdr import Clips
from rgdepth.prepare import check_assets


class ReleaseTests(unittest.TestCase):
    def test_uncached_split_stays_in_memory(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds = ReadOnlyScenes.__new__(ReadOnlyScenes)
            ds.nusc = SimpleNamespace(
                dataroot=tmp, version="v1.0-trainval", _token2ind={}
            )
            ds.get_samples_below_velocity = Mock(
                return_value=[{"token": "b"}, {"token": "a"}]
            )
            ds.drop_static_samples()
            ds.get_samples_below_velocity.assert_called_once_with(0.5)
            self.assertEqual(ds.nusc._token2ind["sample"], {"b": 0, "a": 1})
            self.assertFalse(list(Path(tmp).iterdir()))

    def test_missing_inputs_name_the_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError) as exc:
                check_assets(Path(tmp), Path(tmp))
            self.assertIn("translated/night", str(exc.exception))
            self.assertIn("teacher_encoder.pth", str(exc.exception))

    def test_camera_folder_may_be_linked_but_path_cannot_escape(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp)
            (parent / "actual/CAM_FRONT").mkdir(parents=True)
            (parent / "samples").symlink_to(parent / "actual", target_is_directory=True)
            (parent / "actual/CAM_FRONT/out.jpg").symlink_to(parent / "other.jpg")
            for name in ("../other.jpg", "/other.jpg", "samples/CAM_FRONT/out.jpg"):
                clips = Clips(parent, {"rows": [{"image": name}]}, (320, 576))
                self.assertEqual(clips.sources["samples"], parent / "actual/CAM_FRONT")
                with self.assertRaises(ValueError):
                    clips[0]
