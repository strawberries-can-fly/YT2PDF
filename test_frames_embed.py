import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import frames_embed


class StreamingPlateauTests(unittest.TestCase):
    def test_embed_series_keeps_its_array_api(self):
        frames = [
            (index, float(index), np.zeros((224, 224, 3), dtype=np.uint8))
            for index in range(3)
        ]
        embedder = lambda images: np.tile([1.0, 0.0], (len(images), 1))
        with patch.object(frames_embed, "_stream", return_value=iter(frames)), \
                contextlib.redirect_stdout(io.StringIO()):
            times, embeddings = frames_embed.embed_series("unused", embedder, batch=2)

        np.testing.assert_array_equal(times, [0.0, 1.0, 2.0])
        self.assertEqual(embeddings.shape, (3, 2))
        np.testing.assert_allclose(np.linalg.norm(embeddings, axis=1), 1.0)

    def test_streamed_windows_match_batch_plateau_detector(self):
        rng = np.random.default_rng(7)
        base_a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        base_b = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        vectors = []
        for base, count in ((base_a, 7), (base_b, 8), (base_a, 5)):
            for _ in range(count):
                vector = base + rng.normal(0, 0.001, size=3).astype(np.float32)
                vectors.append(vector / np.linalg.norm(vector))
        embeddings = np.stack(vectors)
        times = np.arange(len(embeddings), dtype=np.float64) / 3
        unstable = np.zeros(len(embeddings), dtype=bool)
        unstable[[2, 11]] = True

        streamed = []
        current = []
        min_len = max(1, round(frames_embed.MIN_PLATEAU_SEC * 3))

        def finish():
            if len(current) >= min_len:
                segment = np.stack([sample[2] for sample in current])
                center = segment.mean(axis=0)
                representative = int(np.argmax(segment @ (center / np.linalg.norm(center))))
                streamed.append(frames_embed.Plateau(
                    current[0][0], current[-1][0], current[representative][0]))
            current.clear()

        samples = ((i, times[i], embeddings[i]) for i in range(len(embeddings)))
        for sample, stable in frames_embed._iter_stable_samples(
                samples, unstable, fps=15, every=5, tol=frames_embed.STABLE_TOL,
                win_sec=frames_embed.WIN_SEC):
            if stable:
                current.append(sample)
            else:
                finish()
        finish()

        expected = frames_embed.find_plateaus(
            embeddings, times, unstable=unstable)
        self.assertEqual(streamed, expected)

    def test_keyframe_is_saved_before_embedding_stream_finishes(self):
        vectors = np.array([[1.0, 0.0]] * 6 + [[0.0, 1.0]] * 6, dtype=np.float32)
        consumed = []
        saved_at = []

        def embedding_stream(*_args):
            for index, vector in enumerate(vectors):
                consumed.append(index)
                yield index, index / 3, vector

        def save_frame(*_args, **_kwargs):
            saved_at.append(len(consumed))

        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(frames_embed, "pixel_instability",
                             return_value=np.zeros(len(vectors), dtype=np.int32)), \
                patch.object(frames_embed, "_iter_embeddings", side_effect=embedding_stream), \
                patch.object(frames_embed, "grab_gray", return_value=np.zeros((8, 8), dtype=np.uint8)), \
                patch.object(frames_embed, "different_slides", return_value=True), \
                patch.object(frames_embed.subprocess, "run", side_effect=save_frame), \
                contextlib.redirect_stdout(io.StringIO()):
            result = frames_embed.find_keyframes_embed(
                "unused", Path(tmp) / "frames", lambda _frames: vectors, fps=15, every=5)

        self.assertGreaterEqual(len(result), 2)
        self.assertLess(saved_at[0], len(vectors))


if __name__ == "__main__":
    unittest.main()
