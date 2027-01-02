"""Run with the provider's own Python: .cw/envs/speechmos/bin/python -I providers/speechmos/tests/test_adapter.py"""
import json
import os
import subprocess
import sys
import tempfile
import unittest

import imageio_ffmpeg
import numpy as np
import onnxruntime
import speechmos

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import voice  # noqa: E402

ADAPTER = os.path.join(HERE, "..", "src", "adapter.py")
SOUNDS = os.path.join(HERE, "..", "..", "..", "conformance", "fixtures", "audio")
SPEECH, MUSIC, TONE = (os.path.join(SOUNDS, name) for name in ("speech.flac", "music.ogg", "tone.wav"))
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
RATE = 16000


def noise(seconds, level, seed=0):
    return level * np.random.default_rng(seed).normal(size=round(seconds * RATE))


class VoiceQuality(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        raw = subprocess.run([FFMPEG, "-v", "error", "-i", SPEECH, "-ac", "1", "-ar", str(RATE), "-f", "f32le", "-"],
                             capture_output=True, check=True, stdin=subprocess.DEVNULL).stdout
        cls.speech = np.frombuffer(raw, "<f4")          # 11 seconds
        cls.process = subprocess.Popen([sys.executable, "-I", ADAPTER], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                       stderr=subprocess.DEVNULL, text=True, encoding="utf-8")

    @classmethod
    def tearDownClass(cls):
        cls.process.stdin.close()
        cls.process.wait()
        cls.process.stdout.close()
        cls.folder.cleanup()

    def path(self, name):
        return os.path.join(self.folder.name, name)

    def ffmpeg(self, name, *arguments, sound=None):
        subprocess.run([FFMPEG, "-y", "-v", "error", *arguments, self.path(name)], check=True,
                       **({"stdin": subprocess.DEVNULL} if sound is None else {"input": sound}))
        return self.path(name)

    def write(self, name, *channels, codec="pcm_f32le"):
        return self.ffmpeg(name, "-f", "f32le", "-ar", str(RATE), "-ac", str(len(channels)), "-i", "-", "-c:a", codec,
                           sound=np.stack(channels, 1).astype("<f4").tobytes())

    def ask(self, method, params):
        self.process.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}) + "\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        self.assertTrue(line, "the provider died")
        return json.loads(line)

    def invoke(self, path, **settings):
        return self.ask("invoke", {"capability": "audio.analyze.voice-quality@1", "inputs": {"audio": {"path": path}},
                                   "settings": settings, "output_dir": self.folder.name})

    def rate(self, path, **settings):
        answer = self.invoke(path, **settings)
        self.assertIn("result", answer, answer)
        with open(answer["result"]["outputs"]["report"]["path"], encoding="utf-8") as file:
            return json.load(file)

    def refused(self, path, code, words):
        data = self.invoke(path)["error"]["data"]
        self.assertEqual(data["code"], code, data)
        self.assertIn(words, data["message"])
        self.assertTrue(data["fix"])

    def assertAlike(self, report, other, delta=0.05):
        for name in ("overall", "voice", "background"):
            self.assertAlmostEqual(report[name], other[name], delta=delta + 1e-9, msg=name)

    def noted(self, report, words):
        return any(words in note for note in report["notes"])

    def long_speech(self, seconds):
        return np.resize(self.speech, seconds * RATE)

    def test_describe(self):
        self.assertEqual(self.ask("describe", {})["result"]["bindings"], ["audio.analyze.voice-quality@1"])

    # scores

    def test_the_scores_are_those_of_the_model_and_its_formulas(self):
        sound = self.speech[:voice.WINDOW] + noise(9.01, 0.01)
        report = self.rate(self.write("window.wav", sound))
        # noise all the time leaves no part out, so this is the plain loudness of the whole window
        levels = np.square(sound).reshape(-1)[:voice.WINDOW // 320 * 320].reshape(-1, 320).mean(axis=1)
        sound = sound * 10 ** (-27 / 20) / np.sqrt(levels[levels > 0.01 * levels[levels > 1e-5 * levels.max()].mean()].mean())
        folder = os.path.dirname(speechmos.__file__)
        model = onnxruntime.InferenceSession(os.path.join(folder, "dnsmos_models", "sig_bak_ovr.onnx"), providers=["CPUExecutionProvider"])
        a, b, c = (float(x) for x in model.run(None, {"input_1": sound.astype(np.float32)[None]})[0][0])
        wanted = {"voice": -0.08397278 * a * a + 1.22083953 * a + 0.0052439,
                  "background": -0.13166888 * b * b + 1.60915514 * b - 0.39604546,
                  "overall": -0.06766283 * c * c + 1.11546468 * c + 0.04602535}
        self.assertAlike(report, wanted, delta=0.011)
        self.assertEqual(len(report["timeline"]), 1)

    def test_known_scores_of_a_real_voice(self):
        report = self.rate(SPEECH)
        self.assertAlike(report, {"overall": 2.7, "voice": 3.42, "background": 3.2})
        self.assertEqual((report["rating"], report["seconds"]), ("some noise", 11))
        self.assertEqual([(part["start"], part["end"]) for part in report["timeline"]], [(0, 9.01), (1.99, 11)])
        for name in ("overall", "voice", "background"):
            self.assertAlmostEqual(report[name], np.mean([part[name] for part in report["timeline"]]), delta=0.011)
        self.assertEqual(len(report["notes"]), 1)
        self.assertTrue(self.noted(report, "not a listening test"))

    def test_more_noise_gives_a_lower_background_score(self):
        scores = [self.rate(self.write("noisy.wav", self.speech[:9 * RATE] + noise(9, level)))["background"]
                  for level in (0, 0.01, 0.03, 0.1)]
        for cleaner, noisier in zip(scores, scores[1:]):
            self.assertLess(noisier + 0.2, cleaner, scores)

    def test_ratings(self):
        clean = self.rate(self.write("clean.wav", self.speech[3 * RATE:8 * RATE]))
        self.assertEqual((clean["rating"], clean["worst_moments"]), ("clean", []))
        noisy = self.rate(self.write("noisy.wav", self.speech[:5 * RATE] + noise(5, 0.1)))
        self.assertEqual((noisy["rating"], len(noisy["worst_moments"])), ("noisy", 1))

    def test_two_runs_give_the_same_report(self):
        self.assertEqual(self.rate(SPEECH), self.rate(SPEECH))

    # the worst moments

    def test_a_short_loud_noise_is_found(self):
        sound = self.long_speech(60)
        sound[30 * RATE:32 * RATE] += noise(2, 0.3)
        worst = self.rate(self.write("burst.wav", sound))["worst_moments"][0]
        self.assertLessEqual(worst["start"], 30)
        self.assertGreaterEqual(worst["end"], 32)
        self.assertLessEqual(worst["end"] - worst["start"], 18.1)

    def test_noise_in_the_last_2_seconds_is_found(self):
        sound = self.long_speech(25)
        before = self.rate(self.write("before.wav", sound))["timeline"][-1]["background"]
        sound[-2 * RATE:] += noise(2, 0.3)
        report = self.rate(self.write("end.wav", sound))
        self.assertEqual(report["worst_moments"][0]["end"], 25)
        self.assertLess(report["timeline"][-1]["background"], before - 0.5)

    def test_the_number_of_worst_moments(self):
        self.assertEqual(self.rate(SPEECH, worst_moments=0)["worst_moments"], [])
        self.assertEqual(len(self.rate(SPEECH, worst_moments=1)["worst_moments"]), 1)

    def moments(self, scores, most=5):
        windows = [(3 * n * RATE, 3 * n * RATE + voice.WINDOW, (3, score, 3)) for n, score in enumerate(scores) if score]
        return [(round(start / RATE), round(stop / RATE), scores[1]) for start, stop, scores in voice._worst(windows, most)]

    def test_overlapping_windows_are_one_moment(self):
        self.assertEqual(self.moments([4, 4, 4, 2, 2.1, 2, 4, 4, 4]), [(9, 24, 2)])
        self.assertEqual(self.moments([2] * 20), [(0, 66, 2)])
        self.assertEqual(self.moments([4, 3, 2, 3, 4, 4, 4, 4, 3.5, 4]), [(6, 15, 2), (24, 33, 3.5)])      # its neighbours are not listed again
        self.assertEqual(self.moments([2, 0, 0, 0, 2.5, 4]), [(0, 9, 2), (12, 21, 2.5)])                    # silence between them
        self.assertEqual(self.moments([2, 4, 4, 4, 2.5, 4], most=1), [(0, 9, 2)])
        self.assertEqual(self.moments([3.6, 3.7, 3.596]), [])

    # volume

    def test_the_volume_makes_no_difference(self):
        wanted = self.rate(SPEECH)
        for decibels in (-40, -15, 12):
            with self.subTest(decibels):
                self.assertAlike(self.rate(self.write("volume.wav", self.speech * 10 ** (decibels / 20))), wanted, 0.01)
        quiet = self.rate(self.write("quiet.wav", self.speech / 10, codec="pcm_s16le"))
        self.assertAlike(quiet, wanted)

    def test_a_loud_click_does_not_clip_the_voice(self):
        sound = 0.02 * self.speech
        sound[5 * RATE] = 0.9
        heard = []
        model = type("Model", (), {"score": lambda _, sound: heard.append(sound) or np.ones(3)})()
        voice.rate(self.write("click.wav", sound), {}, self.folder.name, model)
        self.assertAlmostEqual(max(np.abs(sound).max() for sound in heard), 1, 5)
        self.assertEqual(max((np.abs(sound) > 0.999).sum() for sound in heard), 1)

    # left and right

    def test_stereo_sounds_like_mono(self):
        sound, wanted = self.speech, self.rate(SPEECH)
        turned = np.where(np.arange(len(sound)) < 5.0137 * RATE, sound, -sound)
        for name, sides, note in (("both", (sound, sound), False), ("left", (sound, 0 * sound), False), ("right", (0 * sound, sound), False),
                                  ("opposite", (sound, -sound), True), ("nearly opposite", (-0.8 * sound, sound), True),
                                  ("partly opposite", (sound, turned), True)):
            with self.subTest(name):
                report = self.rate(self.write("sides.wav", *sides))
                self.assertAlike(report, wanted)
                self.assertEqual(self.noted(report, "cancel each other out"), note)

    def test_two_people_on_two_sides_are_both_heard(self):
        first = np.where(np.arange(len(self.speech)) < 5 * RATE, self.speech, 0)
        self.assertAlike(self.rate(self.write("people.wav", first, self.speech - first)), self.rate(SPEECH))

    def test_surround_sound(self):
        sound, none = self.speech, 0 * self.speech
        self.assertAlike(self.rate(self.write("surround.wav", none, none, sound, none, none, none)), self.rate(SPEECH))

    # silence, and what is not a voice

    def test_silence_is_refused(self):
        for name, sound in (("nothing", np.zeros(4 * RATE)), ("almost nothing", noise(4, 2e-5)),
                            ("one click", np.where(np.arange(20 * RATE) == 9000, 0.5, 0))):
            with self.subTest(name):
                self.refused(self.write("silent.wav", sound), "audio.silent", "silent")

    def test_long_pauses_are_left_out(self):
        sound = np.concatenate([self.speech[:9 * RATE], np.zeros(30 * RATE), self.speech[:9 * RATE]])
        report = self.rate(self.write("pause.wav", sound))
        self.assertAlmostEqual(report["silent_seconds"], 30, delta=0.5)
        self.assertEqual(report["seconds"], 48)
        self.assertFalse([part for part in report["timeline"] if part["start"] > 9 and part["end"] < 39])
        self.assertEqual(report["timeline"][-1]["end"], 48)
        self.assertGreater(report["voice"], 2.9)

    def test_a_tone_and_music_are_not_a_voice(self):
        for path in (TONE, MUSIC):
            with self.subTest(os.path.basename(path)):
                report = self.rate(path)
                self.assertEqual(report["rating"], "noisy")
                self.assertLess(report["overall"], 1.6)
        self.assertTrue(self.noted(report, "No clear voice was found"))

    # length

    def test_short_recordings(self):
        self.refused(self.write("1.wav", self.speech[:RATE]), "audio.too-short", "1.00 seconds")
        for seconds, unsure in ((2, True), (3, True), (5, False), (9, False), (9.01, False)):
            with self.subTest(seconds):
                report = self.rate(self.write("short.wav", self.speech[:round(seconds * RATE)]))
                self.assertEqual([(part["start"], part["end"]) for part in report["timeline"]], [(0, seconds)])
                self.assertEqual((report["seconds"], self.noted(report, "less sure")), (seconds, unsure))
                self.assertGreater(report["voice"], 2.8)

    def test_every_part_is_in_a_window(self):
        for length in (voice.WINDOW, voice.WINDOW + 1, voice.WINDOW + 3 * RATE, 1_000_000):
            starts = voice._windows(length)
            self.assertEqual((starts[0], starts[-1] + voice.WINDOW), (0, length))
            self.assertLessEqual(max(np.diff(starts), default=0), 3 * RATE)

    def test_more_than_an_hour_is_refused(self):
        path = self.ffmpeg("long.flac", "-f", "lavfi", "-i", "anullsrc=r=8000:cl=mono:d=3700")
        self.refused(path, "audio.too-long", "60 minutes")

    # files

    def test_file_types(self):
        wanted = self.rate(SPEECH)
        for name, arguments in (("voice.mp3", ["-b:a", "192k"]), ("voice.flac", []), ("voice.ogg", ["-c:a", "libvorbis", "-q:a", "8"]),
                                ("voice.wav", []), ("48k.wav", ["-ar", "48000"])):
            with self.subTest(name):
                self.assertAlike(self.rate(self.ffmpeg(name, "-i", SPEECH, *arguments)), wanted, 0.15)

    def test_the_sound_of_a_video(self):
        film = self.ffmpeg("film.mp4", "-f", "lavfi", "-i", "testsrc2=s=64x36:r=10:d=13", "-i", SPEECH, "-c:a", "aac", "-b:a", "192k")
        self.assertAlike(self.rate(film), self.rate(SPEECH), 0.15)
        self.refused(self.ffmpeg("mute.mp4", "-i", film, "-an", "-c", "copy"), "audio.no-sound", "no sound")

    def test_a_name_with_spaces_and_other_letters(self):
        self.assertEqual(self.rate(self.ffmpeg("meine Stimme \u00e4\u00f6 \u58f0\u97f3 \u0622\u0648\u0627\u0632.flac", "-i", SPEECH, "-c", "copy")), self.rate(SPEECH))

    def test_damaged_files(self):
        with open(self.path("text.wav"), "w", encoding="utf-8") as file:
            file.write("this is not a sound" * 100)
        self.refused(self.path("text.wav"), "audio.unreadable", "damaged")
        self.refused(self.path("missing.wav"), "audio.unreadable", "damaged")
        for name in ("cut.wav", "cut.ogg", "cut.flac", "cut.mp3"):
            with self.subTest(name):
                with open(self.ffmpeg("whole-" + name, "-i", SPEECH), "rb") as file:
                    data = file.read()
                with open(self.path(name), "wb") as file:
                    file.write(data[:len(data) * 6 // 10])
                self.refused(self.path(name), "audio.incomplete", "cut off")
        with open(SPEECH, "rb") as file:
            data = bytearray(file.read())
        data[len(data) // 2:len(data) // 2 + 3000] = bytes(3000)
        with open(self.path("holes.flac"), "wb") as file:
            file.write(data)
        self.refused(self.path("holes.flac"), "audio.incomplete", "damaged")


if __name__ == "__main__":
    unittest.main()
