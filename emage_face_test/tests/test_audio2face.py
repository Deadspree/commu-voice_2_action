import numpy as np
import pytest

from emage_face_test.audio2face import audio_windows, model_emotion, rigid_transform
from emage_face_test.audio2face_geometry import mesh_arrays
from emage_face_test.sentence_pipeline import validate_request


def test_windows_are_centered_and_zero_padded_without_time_shift():
    samples = np.arange(8, dtype=np.float32) + 1
    actual = audio_windows(samples, [0, 1, 4], sample_rate=4, fps=2, window=6, offset=3)[:, 0]
    np.testing.assert_array_equal(
        actual, [[0, 0, 0, 1, 2, 3], [0, 1, 2, 3, 4, 5], [6, 7, 8, 0, 0, 0]]
    )


def test_30hz_window_positions_use_rational_sample_stride():
    samples = np.arange(20000, dtype=np.float32)
    actual = audio_windows(samples, [15, 16, 17])
    np.testing.assert_array_equal(actual[:, 0, 4160], [8000, 8533, 9066])


def test_implicit_emotion_uses_named_shot_and_frame(tmp_path):
    database = np.arange(6 * 16, dtype=np.float32).reshape(6, 16)
    np.savez(
        tmp_path / "implicit_emo_db.npz",
        emo_spec_names=np.array([b"other", b"neutral"]),
        emo_spec_start=[0, 3],
        emo_spec_size=[3, 3],
        emo_db=database,
    )
    actual = model_emotion(tmp_path, dict(source_shot="neutral", source_frame=1))
    np.testing.assert_array_equal(actual[:16], database[4])
    np.testing.assert_array_equal(actual[16:], 0)
    with pytest.raises(ValueError):
        model_emotion(tmp_path, dict(source_shot="neutral", source_frame=3))


def test_jaw_fit_recovers_known_rigid_transform():
    source = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1.0]], float)
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
    translation = np.array([2, 3, 4.0])
    target = source @ rotation.T + translation
    points = np.array([[2, -1, 0.5], [-3, 4, 1.0]])
    np.testing.assert_allclose(
        rigid_transform(source, target, points), points @ rotation.T + translation, atol=1e-12
    )


def test_maya_polygon_edges_triangulate_in_order():
    block = """setAttr ".vt[0:3]" 0 0 0 1 0 0 1 1 0 0 1 0;
    setAttr ".ed[0:3]" 0 1 0 1 2 0 2 3 0 3 0 0;
    setAttr ".fc[0]" -type "polyFaces" f 4 0 1 2 3 mu 0 4 0 1 2 3;"""
    vertices, faces = mesh_arrays(block)
    assert vertices.shape == (4, 3)
    np.testing.assert_array_equal(faces, [[0, 1, 2], [0, 2, 3]])
    with pytest.raises(ValueError, match="loop"):
        mesh_arrays(block.replace("f 4 0 1 2 3", "f 4 0 2 1 3"))


def test_wav_request_accepts_audio_without_a_sentence(tmp_path):
    path = tmp_path / "voice.wav"
    path.write_bytes(b"header checked by audio reader")
    assert validate_request(dict(audioPath=str(path)))[0] == ""
    with pytest.raises(ValueError, match="WAV"):
        validate_request(dict(audioPath=str(tmp_path / "missing.wav")))
