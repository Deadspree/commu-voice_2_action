import json

import numpy as np
import pytest

from emage_face_test.sentence_pipeline import combine_face, prepare_audio, validate_request


def test_short_speech_is_preserved_then_padded_for_emage():
    audio = np.linspace(-0.2, 0.2, 16000, dtype=np.float32)
    playback, inference, timing = prepare_audio(audio)
    np.testing.assert_array_equal(playback[: len(audio)], audio)
    assert np.count_nonzero(playback[len(audio) :]) == 0
    assert timing["playbackSeconds"] == 4 and timing["outputFrames"] == 121
    assert (timing["inferenceFrames"] - 4) % 60 == 0
    assert (timing["inferenceFrames"] - 4) >= timing["outputFrames"]
    assert len(inference) > len(playback)


@pytest.mark.parametrize("seconds", [4, 4.13, 6.7624375, 8, 15.9, 60])
def test_audio_frame_alignment_never_truncates_speech(seconds):
    audio = np.ones(round(seconds * 16000), np.float32)
    playback, inference, timing = prepare_audio(audio)
    assert len(playback) >= len(audio)
    assert abs(len(playback) / 16000 - (timing["outputFrames"] - 1) / 30) < 1 / 16000
    assert len(inference) * 30 // 16000 == timing["inferenceFrames"]
    assert timing["inferenceFrames"] - 4 >= timing["outputFrames"]


def test_invalid_or_overlong_audio_is_rejected():
    for audio in [np.array([]), np.array([np.nan]), np.zeros((4, 2)), np.zeros(16000 * 61)]:
        with pytest.raises(ValueError):
            prepare_audio(audio)


def test_face_merge_preserves_body_channels_and_checks_alignment(tmp_path):
    body = np.arange(27, dtype=float).reshape(3, 9)
    path = tmp_path / "packets.jsonl"
    packets = [
        dict(timestamp_ms=round(i * 1000 / 30), angles=[0] * 9 + [1, 2, 3, 4, 5]) for i in range(3)
    ]
    path.write_text("\n".join(json.dumps(p) for p in packets))
    merged = combine_face(body, path)
    np.testing.assert_array_equal(merged[:, :9], body)
    np.testing.assert_array_equal(merged[:, 9:], np.tile([1, 2, 3, 4, 5], (3, 1)))
    packets[1]["timestamp_ms"] = 0
    path.write_text("\n".join(json.dumps(p) for p in packets))
    with pytest.raises(ValueError, match="timestamps"):
        combine_face(body, path)
    path.write_text("")
    with pytest.raises(ValueError, match="counts"):
        combine_face(body, path)


def test_sentence_request_bounds_and_shell_characters_remain_text():
    text = 'Hello "CommU"; $(this is text)'
    assert validate_request(dict(sentence=text))[0] == text
    for request in [
        dict(sentence=" "),
        dict(sentence="x" * 1001),
        dict(sentence="Hi", wordsPerMinute=0),
    ]:
        with pytest.raises(ValueError):
            validate_request(request)
