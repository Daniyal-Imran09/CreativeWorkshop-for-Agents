"""Tests for audio.mix.microphones. The voices and the room are made here, so the right mix is known exactly."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
import zipfile

import numpy as np
import soundfile
from scipy import signal

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
import mix_mics  # noqa: E402

SPEECH = os.path.join(HERE, *[os.pardir] * 3, "conformance", "fixtures", "audio", "speech.flac")
RATE = 48000
SECONDS = 12


def voice(pitch, turns, seed):
    """Syllables of a tone with overtones between the given times."""
    at = np.arange(SECONDS * RATE) / RATE
    tone = sum(np.sin(2 * np.pi * pitch * n * at + seed * n) / n for n in range(1, 12))
    talking = np.zeros(len(at))
    for start, end in turns:
        talking[(at >= start) & (at < end)] = 1
    return 0.12 * tone * talking * np.clip(1.5 * np.sin(2 * np.pi * 2 * at + seed) + 0.7, 0, 1)


def db(sound):
    return 10 * np.log10(np.mean(np.square(sound)) + 1e-20)


def between(sound, start, end):
    return sound[round(start * RATE):round(end * RATE)]


class MixMicsTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        self.anna = voice(210, [(0.5, 4), (8, 11.5)], 1)
        self.ben = voice(120, [(4.5, 7.5), (8, 11.5)], 2)

    def heard(self, own, others, gain=1.0, seed=0, bleed=0.15):
        """What a microphone records: its speaker, the others a few milliseconds later, and noise."""
        sound = own + sum(bleed * np.roll(other, 150 + 40 * n) for n, other in enumerate(others))
        return gain * (sound + np.random.default_rng(seed).normal(0, 0.0005, len(own)))

    def mix(self, recordings, rate=RATE, **settings):
        path = os.path.join(self.folder, "mics.zip")
        with zipfile.ZipFile(path, "w") as archive:
            for name, sound in recordings.items():
                wav = os.path.join(self.folder, "one.wav")
                soundfile.write(wav, sound, rate, subtype="FLOAT")
                archive.write(wav, name)
        result = mix_mics.mix(path, settings, self.folder)
        sound, rate = soundfile.read(result["audio"]["path"], always_2d=True)
        self.assertEqual(rate, RATE)
        with open(result["report"]["path"], encoding="utf-8") as f:
            report = json.load(f)
        return sound, report["microphones"], result["audio"]["props"]

    def two(self, **settings):
        return self.mix({"anna.wav": self.heard(self.anna, [self.ben], seed=1),
                         "ben.wav": self.heard(self.ben, [self.anna], gain=0.25, seed=2)}, **settings)

    def test_removes_the_voice_that_arrives_late_in_the_other_microphone(self):
        sound, _, _ = self.two(even=False, turn_down=40)
        mine = between(sound[:, 0], 1, 3.8)
        self.assertLess(db(mine - between(self.anna, 1, 3.8)), db(between(self.anna, 1, 3.8)) - 30)
        added = self.heard(self.anna, [self.ben], seed=1) + self.heard(self.ben, [self.anna], seed=2)
        self.assertGreater(db(between(added - self.anna, 1, 3.8)), db(between(self.anna, 1, 3.8)) - 20)

    def test_makes_the_speakers_equally_loud(self):
        sound, report, _ = self.two()
        self.assertAlmostEqual(db(between(sound, 1, 3.8)), db(between(sound, 5, 7)), delta=1.5)
        self.assertAlmostEqual(report[1]["raised_db"] - report[0]["raised_db"], 12, delta=1.5)
        sound, report, _ = self.two(even=False)
        self.assertGreater(db(between(sound, 1, 3.8)) - db(between(sound, 5, 7)), 9)
        self.assertEqual([m["raised_db"] for m in report], [0, 0])

    def test_keeps_both_voices_when_two_people_talk_at_once(self):
        sound, _, _ = self.two()
        spectrum = np.abs(np.fft.rfft(between(sound[:, 0], 8.5, 11)))
        size = len(between(sound, 8.5, 11)) / RATE
        anna, ben = (spectrum[round(pitch * size) - 3:round(pitch * size) + 4].max() for pitch in (210, 120))
        self.assertLess(abs(20 * np.log10(anna / ben)), 4)

    def test_does_not_add_up_the_noise(self):
        silent = np.zeros(SECONDS * RATE)
        mics = {f"{n}.wav": self.heard(own, [other], seed=n) for n, (own, other) in enumerate(
            [(self.anna, self.ben), (self.ben, self.anna), (silent, self.anna), (silent, self.ben)])}
        sound, report, props = self.mix(mics, turn_down=60)
        self.assertLess(db(between(sound, 7.6, 7.9)), db(np.full(9, 0.0005)) + 1.5)
        self.assertEqual([m["speaker"] for m in report], [True, True, False, False])
        self.assertEqual((props["microphones"], props["speakers"]), (4, 2))

    def test_an_interjection_opens_its_microphone(self):
        ben = voice(120, [(2.2, 2.9), (4.5, 7.5)], 2)
        sound, _, _ = self.mix({"anna.wav": self.heard(self.anna, [ben], seed=1), "ben.wav": self.heard(ben, [self.anna], seed=2)},
                               turn_down=60, even=False)
        part, own = between(sound[:, 0], 2.3, 2.8), between(ben, 2.3, 2.8)
        self.assertGreater(np.dot(part, own) / np.dot(own, own), 0.5)

    def test_one_speaker_recorded_twice_is_kept_once(self):
        close, far = self.heard(self.anna, [], seed=1), self.heard(np.roll(self.anna, 200) * 0.3, [], seed=2)
        sound, report, _ = self.mix({"a-far.wav": far, "b-close.wav": close})
        self.assertEqual([m["speaker"] for m in report], [False, True])
        self.assertLess(db(between(sound[:, 0] - self.anna, 1, 3.8)), db(between(self.anna, 1, 3.8)) - 30)

    def test_recordings_with_the_pauses_cut_to_silence(self):
        sound, report, _ = self.mix({"a.wav": self.anna + 0.1 * np.roll(self.ben, 150), "b.wav": 0.3 * (self.ben + 0.1 * np.roll(self.anna, 150))})
        self.assertEqual([m["speaker"] for m in report], [True, True])
        self.assertAlmostEqual(db(between(sound, 1, 3.8)), db(between(sound, 5, 7)), delta=1.5)

    def test_the_same_recording_twice_does_not_get_louder(self):
        same = self.heard(self.anna, [], seed=1)
        sound, _, _ = self.mix({"a.wav": same, "b.wav": same})
        self.assertAlmostEqual(db(sound), db(same), delta=0.2)

    def test_loudness_of_the_recordings_does_not_change_the_balance(self):
        _, loud, _ = self.two()
        _, quiet, _ = self.mix({"anna.wav": 0.1 * self.heard(self.anna, [self.ben], seed=1),
                                "ben.wav": 0.1 * self.heard(self.ben, [self.anna], gain=0.25, seed=2)})
        for a, b in zip(loud, quiet):
            self.assertAlmostEqual(a["speaking_seconds"], b["speaking_seconds"], delta=0.2)
            self.assertAlmostEqual(a["raised_db"], b["raised_db"], delta=0.2)

    def test_spreads_the_speakers_from_left_to_right(self):
        sound, _, props = self.two(spread=1, turn_down=60)
        self.assertEqual(props["channels"], 2)
        first, second = between(sound, 1, 3.8), between(sound, 5, 7)
        self.assertGreater(db(first[:, 0]) - db(first[:, 1]), 25)
        self.assertGreater(db(second[:, 1]) - db(second[:, 0]), 25)

    def test_never_clips(self):
        sound, _, _ = self.mix({"a.wav": 6 * self.heard(self.anna, [self.ben], seed=1), "b.wav": 6 * self.heard(self.ben, [self.anna], seed=2)})
        self.assertLessEqual(np.abs(sound).max(), 0.971)

    def test_other_rates_and_lengths(self):
        a, b = self.heard(self.anna, [self.ben], seed=1)[::2], self.heard(self.ben, [self.anna], seed=2)[::2][:-5 * RATE // 2]
        sound, report, props = self.mix({"a.wav": a, "b.wav": b}, rate=RATE // 2)
        self.assertAlmostEqual(props["duration"], SECONDS, delta=0.01)
        self.assertEqual([m["speaker"] for m in report], [True, True])
        self.assertTrue(np.isfinite(sound).all())

    def heard_as(self, left, right, name="side.wav", rate=RATE):
        """What the mixer makes of one microphone file, at the scale of the left channel."""
        path = os.path.join(self.folder, name)
        soundfile.write(path, left if right is None else np.stack([left, right], 1), rate, subtype="FLOAT")
        other = os.path.join(self.folder, "other.wav")
        soundfile.write(other, self.ben, RATE, subtype="FLOAT")
        with tempfile.TemporaryDirectory(dir=self.folder) as work:
            return soundfile.read(mix_mics._convert({name: path, "z.wav": other}, work)[0][1])[0]

    def smooth_voice(self):
        """A low tone without syllables, in which every leap would show."""
        return 0.2 * np.sin(2 * np.pi * 150 * np.arange(4 * RATE) / RATE)

    def turned(self, sound, *times):
        """The sound, upside down between every two times."""
        sign = np.ones(len(sound))
        for time in times:
            sign[round(time * RATE):] *= -1
        return sound * sign

    def test_ordinary_microphones_are_mixed_to_one_channel_as_before(self):
        noise = np.random.default_rng(3).normal(0, 0.1, len(self.anna))
        for name, right in (("mono", None), ("equal", self.anna), ("left only", 0 * self.anna), ("different", noise)):
            with self.subTest(name):
                sound = self.heard_as(self.anna, right)
                subprocess.run([mix_mics.imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-i", os.path.join(self.folder, "side.wav"),
                                "-ac", "1", "-c:a", "pcm_f32le", os.path.join(self.folder, "before.wav")], check=True)
                np.testing.assert_array_equal(sound, soundfile.read(os.path.join(self.folder, "before.wav"))[0])

    def test_a_microphone_with_opposite_channels_is_heard(self):
        equal = self.heard_as(self.anna, self.anna)
        np.testing.assert_allclose(self.heard_as(self.anna, -self.anna), equal, atol=1e-6)

    def test_a_change_between_normal_and_opposite_makes_no_click(self):
        voice, scale = self.smooth_voice(), np.sqrt(2)
        for name, left, right in (
                ("right turns over", voice, self.turned(voice, 1.2347)),
                ("left turns over", self.turned(voice, 1.2347), voice),
                ("right turns over for a while", voice, self.turned(voice, 1.2347, 2.7113)),
                ("left turns over for a while", self.turned(voice, 1.2347, 2.7113), voice),
                ("only for a moment", voice, self.turned(voice, 1.2347, 1.2999)),
                ("right, and then left", self.turned(voice, 2.7113), self.turned(voice, 1.2347)),
                ("opposite at the start", voice, -self.turned(voice, 1.2347)),
                ("in the first moment", voice, self.turned(voice, 0.0107))):
            with self.subTest(name):
                sound = self.heard_as(left, right)
                sign = np.sign(np.dot(sound[:RATE], voice[:RATE]))
                np.testing.assert_allclose(sign * sound, scale * voice, atol=0.001)

    def test_nearly_opposite_sides_do_not_make_the_voice_jump(self):
        speech, rate = soundfile.read(SPEECH)           # real words, because in them the share of the mix changes all the time
        voice = signal.resample_poly(speech, RATE, rate)[:6 * RATE]
        hiss = np.random.default_rng(5).normal(0, 0.005, (2, len(voice)))
        late = np.roll(voice, 2)
        for name, left, right in (("hiss", voice + hiss[0], voice + hiss[1]), ("quieter", voice, 0.8 * voice), ("late", voice, late)):
            with self.subTest(name):
                equal, sound = (10 * np.log10(np.mean(self.heard_as(left, side).reshape(-1, RATE // 50) ** 2, axis=1) + 1e-12)
                                for side in (right, 2 * (hiss[1] if name == "hiss" else 0) - right))
                talking = equal > -35
                self.assertGreater(talking.sum(), 100)
                off = (sound - equal)[talking]
                self.assertLess(np.abs(off).max(), 3)
                self.assertLess(np.abs(np.diff(sound - equal))[talking[1:] & talking[:-1]].max(), 6)

    def test_a_change_after_half_a_minute_makes_no_click(self):
        voice = np.tile(self.smooth_voice(), 9)                 # the file is read in blocks of 30 seconds
        np.testing.assert_allclose(self.heard_as(voice, self.turned(voice, 30.0051)), np.sqrt(2) * voice, atol=0.001)

    def test_opposite_microphones_give_the_same_conversation(self):
        anna, ben = self.heard(self.anna, [self.ben], seed=1), self.heard(self.ben, [self.anna], gain=0.25, seed=2)
        wanted, report, _ = self.mix({"anna.wav": np.stack([anna, anna], 1), "ben.wav": np.stack([ben, ben], 1)})
        for name, right in (("whole", -anna), ("partly", self.turned(anna, 2.0113))):
            with self.subTest(name):
                sound, found, _ = self.mix({"anna.wav": np.stack([anna, right], 1), "ben.wav": np.stack([ben, ben], 1)})
                self.assertEqual(found, report)
                self.assertLess(db(sound - wanted), db(wanted) - 50)

    def test_says_what_is_wrong(self):
        silent = np.zeros(RATE)
        for code, recordings in (("archive.count", {"a.wav": self.anna}), ("audio.silent", {"a.wav": silent, "b.wav": silent})):
            with self.subTest(code), self.assertRaises(mix_mics.Stop) as caught:
                self.mix(recordings)
            self.assertEqual(caught.exception.code, code)
        path = os.path.join(self.folder, "bad.zip")
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("a.wav", b"no sound")
            archive.writestr("b.wav", b"no sound")
        with self.assertRaises(mix_mics.Stop) as caught:
            mix_mics.mix(path, {}, self.folder)
        self.assertEqual(caught.exception.code, "audio.no-sound")
        with open(path, "wb") as f:
            f.write(b"no archive")
        with self.assertRaises(mix_mics.Stop) as caught:
            mix_mics.mix(path, {}, self.folder)
        self.assertEqual(caught.exception.code, "archive.invalid")


if __name__ == "__main__":
    unittest.main()
