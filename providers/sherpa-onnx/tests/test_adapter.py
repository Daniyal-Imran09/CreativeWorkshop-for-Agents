"""sherpa-onnx provider tests. Run: .cw/envs/sherpa-onnx/bin/python -I providers/sherpa-onnx/tests/test_adapter.py"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
import wave

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "src")
AUDIO = os.path.join(HERE, "..", "..", "..", "conformance", "fixtures", "audio")
SPEECH, MUSIC = os.path.join(AUDIO, "speech.flac"), os.path.join(AUDIO, "music.ogg")
sys.path.insert(0, SRC)
import classify  # noqa: E402
import recording  # noqa: E402

RATE = recording.RATE


def ffmpeg(*args, data=None):
    return subprocess.run([recording.FFMPEG, "-y", "-v", "error", *args], input=data or b"", capture_output=True, check=True).stdout


def samples(path):
    return np.frombuffer(ffmpeg("-i", path, "-ac", "1", "-ar", str(RATE), "-f", "f32le", "-"), "<f4")


def quiet(seconds):
    return np.zeros(int(seconds * RATE), np.float32)


class Classify(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.provider = subprocess.Popen([sys.executable, "-I", os.path.join(SRC, "adapter.py")], stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, text=True, encoding="utf-8")
        cls.speech, cls.music = samples(SPEECH), samples(MUSIC)

    @classmethod
    def tearDownClass(cls):
        cls.provider.stdin.close()
        cls.provider.wait()
        cls.provider.stdout.close()
        cls.folder.cleanup()

    def path(self, name):
        return os.path.join(self.folder.name, name)

    def wav(self, name, sound, rate=RATE):
        """One row of samples, or one column for each channel."""
        sound = np.asarray(sound)
        with wave.open(self.path(name), "wb") as file:
            file.setnchannels(1 if sound.ndim == 1 else sound.shape[1])
            file.setsampwidth(2)
            file.setframerate(rate)
            file.writeframes(np.rint(np.clip(sound, -1, 1) * 32767).astype("<i2").tobytes())
        return self.path(name)

    def send(self, line):
        self.provider.stdin.write(line + "\n")
        self.provider.stdin.flush()
        return json.loads(self.provider.stdout.readline())

    def ask(self, path, **settings):
        """The report, or what is wrong."""
        with tempfile.TemporaryDirectory(dir=self.folder.name) as out:
            reply = self.send(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
                "capability": "audio.analyze.classify@1", "inputs": {"audio": {"path": path}}, "output_dir": out,
                "settings": {"lowest_score": 0.3, "most_sounds": 20, "only": "", **settings}}}))
            if "error" in reply:
                self.assertEqual(os.listdir(out), [])
                return reply["error"]["data"]
            with open(reply["result"]["outputs"]["sounds"]["path"], encoding="utf-8") as file:
                return json.load(file)

    def times(self, report):
        return {sound["name"]: [(part["start"], part["end"]) for part in sound["stretches"]] for sound in report["sounds"]}

    def assertHeard(self, report, name, *expected):
        found = self.times(report).get(name, [])
        self.assertEqual(len(found), len(expected), f"{name}: {found}")
        for (start, end), (true_start, true_end) in zip(found, expected):
            self.assertLessEqual(max(abs(start - true_start), abs(end - true_end)), 2, f"{name}: {found}")

    def test_speech_and_music_are_named(self):
        for path, name, seconds in ((SPEECH, "Speech", 11), (MUSIC, "Music", 35)):
            report = self.ask(path)
            first = report["sounds"][0]
            self.assertEqual((first["name"], first["seconds"], report["silent"], report["left_out"]), (name, seconds, False, 0))
            self.assertGreater(first["score"], 0.9)
            self.assertEqual(first["stretches"], [{"start": 0, "end": seconds, "score": first["score"]}])
            scores = [sound["score"] for sound in report["sounds"]]
            self.assertEqual(scores, sorted(scores, reverse=True))

    def test_speech_then_music_at_the_right_times(self):
        report = self.ask(self.wav("both.wav", np.concatenate([self.speech, self.music[:12 * RATE]])))
        self.assertHeard(report, "Speech", (0, 11))
        self.assertHeard(report, "Music", (11, 23))
        apart = np.concatenate([quiet(9), self.speech[RATE:2 * RATE], quiet(9), self.speech[RATE:7 * RATE], quiet(8)])
        self.assertHeard(self.ask(self.wav("apart.wav", apart)), "Speech", (9, 10), (19, 25))

    def test_a_sound_at_the_very_end_is_found(self):
        report = self.ask(self.wav("end.wav", np.concatenate([quiet(12.3), self.speech[RATE:2 * RATE]])))
        self.assertHeard(report, "Speech", (12.3, 13.3))
        self.assertEqual(self.times(report)["Speech"][0][1], 13.3)

    def test_silence_gives_an_empty_result(self):
        hiss = np.random.default_rng(1).normal(0, 0.0003, 9 * RATE)
        for sound in (quiet(9), hiss, quiet(2)):       # two silent seconds on their own sound like music to the model
            report = self.ask(self.wav("silence.wav", sound), lowest_score=0.2)
            self.assertEqual((report["sounds"], report["silent"]), ([], True))

    def test_short_recordings_and_stereo(self):
        for seconds in (0.6, 3):
            report = self.ask(self.wav("short.wav", self.speech[RATE:RATE + int(seconds * RATE)]))
            self.assertEqual(self.times(report)["Speech"], [(0, seconds)])
        one, other = self.speech, np.roll(self.speech, 40) * 0.7
        mono, stereo = (self.ask(self.wav("channels.wav", sound)) for sound in (one, np.stack([one, other], 1)))
        self.assertEqual(self.times(mono)["Speech"], self.times(stereo)["Speech"])
        self.assertAlmostEqual(mono["sounds"][0]["score"], stereo["sounds"][0]["score"], delta=0.05)

    def test_the_same_recording_gives_the_same_answer(self):
        self.assertEqual(self.ask(SPEECH, lowest_score=0.1), self.ask(SPEECH, lowest_score=0.1))

    def test_looking_for_some_sounds_only(self):
        report = self.ask(SPEECH, only="siren,  MALE speech, man speaking, speech")
        self.assertEqual([sound["name"] for sound in report["sounds"]], ["Speech", "Male speech, man speaking"])
        self.assertEqual(report["not_heard"], ["Siren"])
        report = self.ask(SPEECH, most_sounds=1)
        self.assertEqual((len(report["sounds"]), report["left_out"] > 0), (1, True))
        for name, closest in (("Aplause", "Applause"), ("dogs", "Dog"), ("Speech, barking", "Bark"), ("silence", "audio.analyze.silence")):
            problem = self.ask(SPEECH, only=name)
            self.assertEqual(problem.get("code"), "audio.unknown-sound")
            self.assertIn(closest, problem["fix"])

    def test_pieces_in_a_row_become_one_stretch(self):
        def joined(*scores, starts=(0, 2, 4, 6, 7), total=11):
            return [(part["start"], part["end"], part["score"]) for part in classify.stretches(starts, scores, 0.3, total)]

        self.assertEqual(joined(0, 0.5, 0.9, 0, 0), [(4, 6, 0.9)])
        self.assertEqual(joined(0, 0, 0.5, 0, 0), [(5, 7, 0.5)])               # heard in the middle of one piece only
        self.assertEqual(joined(0.4, 0, 0, 0.3, 0.6), [(0, 2, 0.4), (8, 11, 0.6)])
        self.assertEqual(joined(0, 0, 0, 0, 0.6), [(9, 11, 0.6)])
        self.assertEqual(joined(0.29, 0, 0, 0, 0), [])

    def test_what_cannot_be_judged_is_explained(self):
        whole = self.wav("whole.wav", self.speech)
        for kind, extra in (("wav", ()), ("ogg", ()), ("mp3", ()), ("mkv", ("-c:a", "aac"))):
            ffmpeg("-i", whole, *extra, self.path(f"whole.{kind}")) if kind != "wav" else None
            with open(self.path(f"whole.{kind}"), "rb") as file:
                data = file.read()
            with open(self.path(f"cut.{kind}"), "wb") as file:
                file.write(data[:len(data) // 5 * 3])
        with open(self.path("text.mp3"), "wb") as file:
            file.write(b"not a sound " * 99)
        ffmpeg("-f", "lavfi", "-i", "color=s=64x64:r=5:d=1", self.path("film.mp4"))
        self.wav("long.wav", quiet((4 * 3600 + 60) * 100 / RATE), rate=100)
        self.wav("tiny.wav", self.speech[:RATE // 4])
        self.wav("empty.wav", self.speech[:0])
        for name, code in (("film.mp4", "audio.no-sound"), ("text.mp3", "audio.unreadable"), ("cut.wav", "audio.incomplete"),
                           ("cut.ogg", "audio.incomplete"), ("cut.mp3", "audio.incomplete"), ("cut.mkv", "audio.incomplete"),
                           ("tiny.wav", "audio.too-short"), ("empty.wav", "audio.too-short"), ("long.wav", "audio.too-long")):
            with self.subTest(file=name):
                problem = self.ask(self.path(name))
                self.assertEqual(problem.get("code"), code, problem)
                self.assertTrue(problem["message"] and problem["fix"])

    def test_bad_requests_do_not_break_the_next_one(self):
        for line in ("bad json", "[]"):
            self.assertEqual(self.send(line)["error"]["data"]["code"], "protocol.invalid-request")
        reply = self.send('{"method": "describe", "id": 42}')
        self.assertEqual((reply["id"], reply["result"]["bindings"]), (42, ["audio.analyze.classify@1"]))


if __name__ == "__main__":
    unittest.main()
