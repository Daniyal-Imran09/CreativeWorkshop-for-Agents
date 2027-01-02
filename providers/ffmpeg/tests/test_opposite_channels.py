"""Left and right can be opposite, all the time or for a while. Their mix is silent then, but people hear the sound."""
import array
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
import wave

import imageio_ffmpeg

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import adapter  # noqa: E402
import auto_clip  # noqa: E402
import opposite  # noqa: E402
import subtitle_sync  # noqa: E402

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
# Words of a 300 Hz tone with pauses, 6 seconds long
VOICE = "0.3*sin(2*PI*300*t)*(0.6+0.4*sin(2*PI*3*t))*(between(t,0.5,2.2)+between(t,3,5.3))"
TURN = 1.3137         # an odd moment in the middle of a word
SIDES = {"mono": VOICE, "equal": f"{VOICE}|{VOICE}", "opposite": f"{VOICE}|-1*{VOICE}",
         "partly": f"{VOICE}|{VOICE}*(1-2*gte(t,{TURN}))", "between": f"{VOICE}|{VOICE}*(1-2*between(t,{TURN},4.1071))",
         "left": f"{VOICE}|0", "right": f"0|{VOICE}"}


def decibels(samples):
    return 10 * math.log10(max(1e-12, math.sumprod(samples, samples) / max(1, len(samples))))


class OppositeChannelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.paths = {name: cls.sound(name + ".wav", source) for name, source in SIDES.items()}

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    @classmethod
    def sound(cls, name, source, seconds=6, codec="pcm_s24le", layout=None):
        path = os.path.join(cls.folder.name, name)
        subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i", f"aevalsrc='{source}':s=48000:d={seconds}"
                        + (f":c={layout}" if layout else ""), "-c:a", codec, path], check=True)
        return path

    def out(self):
        return tempfile.mkdtemp(dir=self.folder.name)

    def plain(self, path, rate, kind):
        """FFmpeg's own mix, which is what these tools listened to before."""
        samples = array.array(kind)
        samples.frombytes(subprocess.run([FFMPEG, "-v", "error", "-i", path, "-af", "aresample=async=1:first_pts=0", "-ac", "1", "-ar", str(rate),
                                          "-f", {"f": "f32le", "h": "s16le"}[kind], "-"], capture_output=True, check=True).stdout)
        return samples

    # the choice itself

    def test_ordinary_sound_is_the_normal_mix_to_the_last_bit(self):
        different = self.sound("different.wav", "0.3*sin(2*PI*300*t)|0.2*sin(2*PI*440*t+1)")
        surround = self.sound("surround.wav", f"0|0|{VOICE}|0|0.1*sin(2*PI*200*t)|0", layout="5.1")
        for path in (self.paths["mono"], self.paths["equal"], self.paths["left"], self.paths["right"], different, surround):
            for rate, kind in ((16000, "f"), (8000, "h")):
                with self.subTest(path=os.path.basename(path), rate=rate):
                    parts = list(opposite.windows(FFMPEG, path, rate, kind))
                    self.assertFalse(any(hidden for _, hidden in parts))
                    self.assertEqual(sum((samples for samples, _ in parts), array.array(kind)), self.plain(path, rate, kind))

    def test_only_opposite_parts_are_the_difference(self):
        hidden = [hidden for _, hidden in opposite.windows(FFMPEG, self.paths["between"], 16000)]
        self.assertEqual(hidden.index(True), int(TURN * 50) + 1)
        self.assertEqual(len(hidden) - 1 - hidden[::-1].index(True), int(4.1071 * 50) - 1)

    def test_nearly_opposite_is_judged_at_one_percent_of_the_energy(self):
        for right, expected in ((-0.82, True), (-0.78, False)):        # the mix is then 9% and 11% of the left channel
            with self.subTest(right=right):
                path = self.sound("nearly.wav", f"0.3*sin(2*PI*300*t)|{right}*0.3*sin(2*PI*300*t)", 1)
                self.assertEqual({hidden for _, hidden in opposite.windows(FFMPEG, path, 16000)}, {expected})

    # find clips and auto clip

    def test_levels_and_peak_of_ordinary_sound_stay_the_same(self):
        for name in ("mono", "equal", "left", "right"):
            with self.subTest(name):
                samples = self.plain(self.paths[name], 16000, "f")
                levels, peak = auto_clip.envelope(FFMPEG, self.paths[name])
                expected = [max(-120.0, decibels(samples[at:at + 320])) for at in range(0, len(samples), 320)]
                self.assertEqual(len(levels), len(expected))
                for level, wanted in zip(levels, expected):
                    self.assertAlmostEqual(level, wanted, 6)
                self.assertAlmostEqual(peak, 20 * math.log10(max(map(abs, samples))), 6)

    def test_levels_and_peak_of_opposite_sound(self):
        wanted, peak = auto_clip.envelope(FFMPEG, self.paths["equal"])
        for name in ("opposite", "partly", "between"):
            with self.subTest(name):
                levels, found = auto_clip.envelope(FFMPEG, self.paths[name])
                self.assertAlmostEqual(found, peak, 1)
                self.assertEqual(len(levels), len(wanted))
                # where a side turns over, 20 ms can hold some of both
                self.assertLess(sorted(abs(a - b) for a, b in zip(levels, wanted) if max(a, b) > -60)[-3], 0.2)
                self.assertLess(max(abs(a - b) for a, b in zip(levels, wanted) if max(a, b) > -60), 11)

    def test_levels_of_a_part_of_opposite_sound(self):
        levels, _ = auto_clip.envelope(FFMPEG, self.paths["partly"], 3.5, 1)
        self.assertEqual(len(levels), 50)
        self.assertGreater(min(levels), -30)

    def test_find_clips_finds_the_same_speech_in_opposite_sound(self):
        film = os.path.join(self.folder.name, "film.mkv")
        found = {}
        for name in ("equal", "opposite", "partly", "left"):
            subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i", "color=gray:s=64x64:r=10:d=6", "-i", self.paths[name],
                            "-c:v", "ffv1", "-c:a", "copy", film], check=True)
            made = adapter.video_analyze_find_clips(film, {"min_duration": 1, "max_duration": 3}, self.out())
            with open(made["clips"]["path"], encoding="utf-8") as file:
                found[name] = [(clip["start"], clip["end"]) for clip in json.load(file)["clips"]]
        self.assertEqual(len(found["equal"]), 2)
        for name, clips in found.items():
            self.assertEqual(clips, found["equal"], name)

    # music under a voice

    def music_under(self, voice):
        """The music in dB at four times: before the voice, before and after the turn, and when it is back."""
        music = self.sound("music.wav", "0.2*sin(2*PI*1000*t)|0.2*sin(2*PI*1000*t)", 6, "pcm_s16le")
        quiet = self.sound("voice16.wav", SIDES[voice], 6, "pcm_s16le") if voice in SIDES else voice
        with wave.open(adapter.audio_mix_duck(quiet, {"fade_back": 0.1}, self.out(), music)["audio"]["path"]) as file:
            samples, rate = array.array("h", file.readframes(file.getnframes()))[::file.getnchannels()], file.getframerate()
        levels = []
        for start, end in ((0.2, 0.45), (0.9, 1.3), (1.5, 2.1), (2.75, 2.95)):
            part = samples[int(start * rate):int(end * rate)]
            turn = 2 * math.pi * 1000 / rate
            found = math.hypot(math.sumprod(part, [math.cos(turn * n) for n in range(len(part))]),
                               math.sumprod(part, [math.sin(turn * n) for n in range(len(part))]))
            levels.append(20 * math.log10(found * 2 / len(part) / 32768))
        return levels

    def test_music_drops_equally_under_every_kind_of_voice(self):
        for name in SIDES:
            with self.subTest(name):
                for level, wanted in zip(self.music_under(name), (-14, -26, -26, -14)):
                    self.assertAlmostEqual(level, wanted, delta=0.5)

    def test_a_voice_in_the_centre_of_surround_sound_still_lowers_the_music(self):
        voice = self.sound("centre.wav", f"0|0|{VOICE}|0|0|0", layout="5.1", codec="pcm_s16le")
        for level, wanted in zip(self.music_under(voice), (-14, -26, -26, -14)):
            self.assertAlmostEqual(level, wanted, delta=0.5)

    # audiogram

    def bars(self, name):
        """How many pixels are lit in every picture of the audiogram."""
        path = adapter.video_generate_audiogram(self.paths[name], {"width": 120, "color": "#FFFFFF", "background": "#000000"},
                                                self.out())["video"]["path"]
        raw = subprocess.run([FFMPEG, "-v", "error", "-i", path, "-vf", "format=gray", "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
        size = 120 * (len(raw) // 180 // 120 and 214)
        return [sum(value > 160 for value in raw[at:at + size]) for at in range(0, len(raw) - size + 1, size)]

    def test_an_audiogram_shows_opposite_sound_like_equal_sound(self):
        equal = self.bars("equal")
        self.assertGreater(equal[120], 3 * max(1, equal[75]))           # a word, and a pause
        self.assertEqual(self.bars("opposite"), equal)
        partly = self.bars("partly")
        off = [n for n, (a, b) in enumerate(zip(partly, equal)) if abs(a - b) > 0.1 * max(equal)]
        self.assertTrue(all(abs(n / 30 - TURN) < 0.1 for n in off), off)

    def test_ordinary_sound_is_drawn_from_the_file_itself(self):
        for name in ("equal", "left", "right"):
            with self.subTest(name), tempfile.TemporaryDirectory() as folder:
                self.assertFalse(opposite.listen(FFMPEG, self.paths[name], 48000, os.path.join(folder, "heard.f32")))

    def test_an_audiogram_leaves_no_other_file_behind(self):
        folder = self.out()
        adapter.video_generate_audiogram(self.paths["opposite"], {"width": 120}, folder)
        self.assertEqual(os.listdir(folder), ["audiogram.mp4"])

    # subtitle timing

    def test_subtitle_timing_hears_opposite_sound(self):
        wanted = subtitle_sync.decode_loudness(FFMPEG, self.paths["equal"])
        samples = self.plain(self.paths["equal"], 8000, "h")
        self.assertEqual(len(wanted), len(samples) // 160)
        self.assertAlmostEqual(wanted[50], decibels([value / 32768 for value in samples[8000:8160]]), 6)
        for name in ("opposite", "partly", "between"):
            with self.subTest(name):
                levels = subtitle_sync.decode_loudness(FFMPEG, self.paths[name])
                self.assertEqual(subtitle_sync.speech_mask(levels), subtitle_sync.speech_mask(wanted))

    def test_subtitle_timing_still_refuses_a_file_without_sound(self):
        with self.assertRaisesRegex(ValueError, "could not read the sound of the video: .+"):
            subtitle_sync.decode_loudness(FFMPEG, os.path.join(self.folder.name, "missing.wav"))

    # a video for a small file size

    def fitted(self, name, target_mb=0.15):
        """(channels, level in dB of every 20 ms) of the sound after the video was brought under a small size."""
        video = os.path.join(self.folder.name, f"{name}.mkv")
        subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=15:duration=6,noise=alls=20:allf=t",
                        "-i", self.paths[name], "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "copy", video], check=True)
        made = adapter.video_encode_fit_size(video, {"target_mb": target_mb}, self.out())["video"]
        self.assertLessEqual(os.path.getsize(made["path"]), target_mb * 1_000_000)
        raw = subprocess.run([FFMPEG, "-v", "error", "-i", made["path"], "-map", "0:a:0", "-af", "pan=mono|c0=c0", "-ar", "16000",
                              "-f", "f32le", "-"], capture_output=True, check=True).stdout
        samples = array.array("f", raw[:len(raw) // 1280 * 1280])
        return adapter._probe(made["path"])["channels"], [decibels(samples[at:at + 320]) for at in range(0, len(samples), 320)]

    def test_opposite_sound_survives_a_small_file_size(self):
        for name in ("opposite", "partly"):
            with self.subTest(name):
                channels, levels = self.fitted(name)
                self.assertEqual(channels, 2)
                for start, end in ((0.6, 1.2), (1.5, 2.1), (3.1, 5.2)):     # the words, before and after the turn
                    self.assertGreater(min(levels[round(start * 50):round(end * 50)]), -30)

    def test_ordinary_sound_gets_one_channel_in_a_small_file(self):
        for name in ("equal", "left"):
            with self.subTest(name):
                self.assertEqual(self.fitted(name)[0], 1)


if __name__ == "__main__":
    unittest.main()
