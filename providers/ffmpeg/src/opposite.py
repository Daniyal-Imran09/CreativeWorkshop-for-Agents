"""Listen to a recording in one channel, also where left and right are opposite and their mix is silent.

Standard library only. Every 20 ms is judged by itself: the normal mix is used, and the difference of the two
channels only where that mix has next to nothing of what the louder channel has.
"""
import array
import math
import re
import subprocess
import sys
import tempfile

PART = 50             # windows a second
LEFT_OVER = 0.01      # of the energy of the louder channel
SPACED = "aresample=async=1:first_pts=0"      # late sound and gaps become silence, so that times stay true


def is_stereo(ffmpeg, path):
    """Whether the first soundtrack has two channels. Any other number is mixed as FFmpeg does it."""
    about = subprocess.run([ffmpeg, "-hide_banner", "-nostdin", "-i", path], capture_output=True, text=True,
                           encoding="utf-8", errors="replace").stderr
    sound = re.search(r"Stream #0:\d+.*?: Audio: .*? Hz, ([^,\n]+)", about)
    return bool(sound) and sound[1].strip() in ("stereo", "2 channels", "downmix")


def _hidden(mix, other):
    """Whether the mix is nearly silent although a channel is not. FFmpeg gives both the same scale."""
    a, b = math.sumprod(mix, mix), math.sumprod(other, other)
    # The first test is enough for ordinary sound, and is quicker.
    return (a < LEFT_OVER * (a + b + 2 * math.sqrt(a * b))
            and a < LEFT_OVER * (a + b + 2 * abs(math.sumprod(mix, other))))


def windows(ffmpeg, path, rate, kind="f", seek=(), length=(), strict=False):
    """(samples, whether they are the difference of the channels) for every 20 ms. The last one can be shorter.

    `kind` is "f" for floats and "h" for 16 bits. With `strict`, a file that cannot be read raises a ValueError.
    """
    form, inside = {"f": ("f32le", "flt"), "h": ("s16le", "s16")}[kind]
    sides = 2 if is_stereo(ffmpeg, path) else 1
    if sides == 2:
        # Turning one side over and mixing as always gives the difference, as loud as FFmpeg makes the mix itself.
        mono = f"aresample={rate}:ochl=mono:osf={inside}"
        sound = ["-filter_complex", f"[0:a:0]{SPACED},asplit[a][b];[a]{mono}[mix];[b]pan=stereo|c0=c0|c1=-1*c1,{mono}[other];"
                                    "[mix][other]join=inputs=2:channel_layout=stereo:map=0.0-FL|1.0-FR[both]", "-map", "[both]"]
    else:
        sound = ["-map", "0:a:0", "-af", SPACED, "-ac", "1", "-ar", str(rate)]
    hop, width = rate // PART * sides, array.array(kind).itemsize
    with tempfile.TemporaryFile() as log:
        process = subprocess.Popen([ffmpeg, "-hide_banner", "-nostdin", "-v", "error", *seek, "-i", path, *length, *sound,
                                    "-f", form, "-"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=log)
        try:
            while data := process.stdout.read(hop * width * 500):
                samples = array.array(kind)
                samples.frombytes(data[:len(data) - len(data) % (width * sides)])
                if sys.byteorder == "big":
                    samples.byteswap()
                for at in range(0, len(samples), hop):
                    mix = samples[at:at + hop:sides]
                    other = samples[at + 1:at + hop:2] if sides == 2 else None
                    hidden = other is not None and _hidden(mix, other)
                    yield (other if hidden else mix), hidden
            if process.wait() and strict:
                log.seek(0)
                raise ValueError(" ".join(log.read().decode("utf-8", "replace").strip().splitlines()[-4:]))
        finally:
            if process.poll() is None:
                process.kill()
            process.stdout.close()
            process.wait()


def listen(ffmpeg, path, rate, target):
    """Write the sound as raw 32-bit floats in one channel. False when the normal mix is good everywhere."""
    found = False
    with open(target, "wb") as file:
        for samples, hidden in windows(ffmpeg, path, rate):
            found |= hidden
            if sys.byteorder == "big":
                samples.byteswap()
            samples.tofile(file)
    return found
