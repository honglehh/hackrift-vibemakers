"""Text-to-speech for the Digital Friend: a male voice reads its chat lines aloud.

Uses the voices built into Windows, so nothing is installed and no text leaves the
PC. It prefers the newer "OneCore" voices (Microsoft Mark, then David), which
sound more natural than the old desktop ones. A small PowerShell process stays
running in the background: Python sends it one line per sentence, it turns the
text into audio and plays it. Speaking never blocks the game, and a new line
cuts off the one before it, so the voice always matches the latest chat line.

    v = Voice()            # starts the speaker in the background
    v.say("Hi Ana! How are you?")
    v.stop()               # silence now
    v.close()

On other systems (or if Windows speech is missing) ``Voice.available`` is False
and ``say`` does nothing.
"""
from __future__ import annotations

import base64
import hashlib
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error

import config

from . import gemini

VOICES = ("Natural", "Mark", "David", "Guy", "Andrew", "James", "George")   # male voices, best first
RATE = 1.0           # 1.0 = normal speed
CLOUD_RETRY = 45.0   # seconds of Windows voice after a Gemini voice error, then Gemini is tried again
PITCH = "+0%"        # pitch shifts make Windows voices sound more synthetic, so none by default
CACHE_DIR = config.DATA_DIR / "voice_cache"   # Gemini audio kept between runs (git-ignored)
CACHE_FILES = 200    # newest lines kept on disk (a line is ~100-300 KB)

_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
[Console]::InputEncoding = [Text.Encoding]::UTF8
$prefer = @(__VOICES__)
$player = New-Object System.Media.SoundPlayer
try {
  Add-Type -AssemblyName System.Runtime.WindowsRuntime
  $null = [Windows.Media.SpeechSynthesis.SpeechSynthesizer, Windows.Media.SpeechSynthesis, ContentType = WindowsRuntime]
  $null = [Windows.Storage.Streams.DataReader, Windows.Storage.Streams, ContentType = WindowsRuntime]
  $asTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
      $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and
      $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]
  function Wait-Op($op, [Type]$t) { $task = $asTask.MakeGenericMethod($t).Invoke($null, @($op)); $task.Wait(); $task.Result }
  $synth = New-Object Windows.Media.SpeechSynthesis.SpeechSynthesizer
  $all = [Windows.Media.SpeechSynthesis.SpeechSynthesizer]::AllVoices
  $pick = $null
  foreach ($n in $prefer) { if (-not $pick) { $pick = $all | Where-Object { $_.DisplayName -match $n -and $_.Gender -eq 'Male' } | Select-Object -First 1 } }
  if (-not $pick) { $pick = $all | Where-Object { $_.Gender -eq 'Male' } | Select-Object -First 1 }
  if ($pick) { $synth.Voice = $pick }
  $lang = $synth.Voice.Language
  $engine = 'onecore'
  [Console]::Out.WriteLine('READY ' + $synth.Voice.DisplayName)
} catch {
  Add-Type -AssemblyName System.Speech
  $sapi = New-Object System.Speech.Synthesis.SpeechSynthesizer
  try { $sapi.SelectVoiceByHints([System.Speech.Synthesis.VoiceGender]::Male) } catch {}
  $sapi.SetOutputToNull()
  $engine = 'sapi'
  [Console]::Out.WriteLine('READY ' + $sapi.Voice.Name)
}
while ($null -ne ($line = [Console]::In.ReadLine())) {
  if ($line -eq 'STOP') { $player.Stop(); continue }
  if ($line.StartsWith('PLAY ')) {
    try { $player.Stop(); $player.SoundLocation = $line.Substring(5); $player.Load(); $player.Play()
          [Console]::Out.WriteLine('SPOKE file') } catch { [Console]::Out.WriteLine('ERR ' + $_.Exception.Message) }
    continue
  }
  if (-not $line.StartsWith('SAY ')) { continue }
  $text = [Security.SecurityElement]::Escape($line.Substring(4))
  try {
    if ($engine -eq 'onecore') {
      $ssml = "<speak version='1.0' xmlns='http://www.w3.org/2001/10/synthesis' xml:lang='$lang'>" +
              "<prosody rate='__RATE__' pitch='__PITCH__'>$($text -replace '([.!?]) ', '$1<break time=''250ms''/> ')</prosody></speak>"
      $stream = Wait-Op ($synth.SynthesizeSsmlToStreamAsync($ssml)) ([Windows.Media.SpeechSynthesis.SpeechSynthesisStream])
      $size = [uint32]$stream.Size
      $reader = New-Object Windows.Storage.Streams.DataReader($stream.GetInputStreamAt(0))
      $null = Wait-Op ($reader.LoadAsync($size)) ([uint32])
      $bytes = New-Object byte[] $size
      $reader.ReadBytes($bytes)
      $mem = New-Object IO.MemoryStream(,$bytes)
    } else {
      $mem = New-Object IO.MemoryStream
      $sapi.Rate = [int]((__RATE_NUM__ - 1.0) * 10)
      $sapi.SetOutputToWaveStream($mem)
      $sapi.Speak($line.Substring(4))
      $sapi.SetOutputToNull()
      $mem.Position = 0
    }
    $player.Stop()
    $player.Stream = $mem
    $player.Play()
    [Console]::Out.WriteLine('SPOKE ' + $mem.Length)
  } catch {
    [Console]::Out.WriteLine('ERR ' + $_.Exception.Message)
  }
}
"""


def speakable(text: str) -> str:
    """Chat text -> what to read aloud: no "*signs HELLO*" stage directions, no markup,
    one line, trimmed."""
    text = re.sub(r"\*[^*]*\*", " ", str(text or ""))           # *signs HELLO* / *skipped*
    text = re.sub(r"[_#`>\[\]{}<]", " ", text)
    return re.sub(r"\s+", " ", text).strip()[:400]


class Voice:
    """A background speaker. ``say`` queues a line (cutting off the current one)."""

    def __init__(self, voices=VOICES, rate=RATE, pitch=PITCH, start=True):
        self.voices, self.rate, self.pitch = tuple(voices), float(rate), pitch
        self.proc: subprocess.Popen | None = None
        self.name = None              # the voice Windows gave us, once ready
        self.error = None
        self.enabled = True
        self.spoken = 0               # lines played (for tests / the screen)
        self._ready = threading.Event()
        self._lock = threading.Lock()
        # natural voice (Gemini): used while a key is set and it keeps working
        self.cloud_key = None
        self.cloud_retry_at = 0.0     # when to try Gemini again after cloud_error (None = never)
        self.cloud_error = None       # why the natural voice is off for now ("free limit reached" ...)
        self.cloud_speech = gemini.speech
        self._cache: dict = {}        # line -> wav bytes (Replay costs nothing)
        self.cache_dir = CACHE_DIR    # lines already spoken, kept between runs (None = memory only)
        self._want = None             # newest line for the cloud worker
        self._seq = 0
        self._wake = threading.Event()
        self._worker = None
        self._tmp = 0
        if start:
            self.start()

    @property
    def available(self) -> bool:
        return sys.platform == "win32" and self.error is None

    def script(self) -> str:
        names = ", ".join(f"'{v}'" for v in self.voices)
        rate = f"{round((self.rate - 1.0) * 100):+d}%"
        return (_SCRIPT.replace("__VOICES__", names).replace("__RATE_NUM__", f"{self.rate:.2f}")
                .replace("__RATE__", rate).replace("__PITCH__", self.pitch))

    def start(self) -> None:
        if sys.platform != "win32" or self.proc is not None:
            if sys.platform != "win32":
                self.error = "speech needs Windows"
            return
        enc = base64.b64encode(self.script().encode("utf-16-le")).decode()
        try:
            self.proc = subprocess.Popen(
                ["powershell", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                 "-EncodedCommand", enc],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except OSError as exc:
            self.error = f"no PowerShell: {exc}"
            return
        threading.Thread(target=self._read, daemon=True, name="voice-out").start()

    def _read(self) -> None:
        for raw in self.proc.stdout:
            line = raw.decode("utf-8", "replace").strip()
            if line.startswith("READY"):
                self.name = line[6:].strip() or "Windows voice"
                self._ready.set()
            elif line.startswith("SPOKE"):
                self.spoken += 1
            elif line.startswith("ERR"):
                self.error = line[4:].strip()[:120] or "speech error"
        if not self._ready.is_set():
            self.error = self.error or "Windows speech did not start"
        self._ready.set()

    def wait_ready(self, timeout=10.0) -> bool:
        return self._ready.wait(timeout) and self.name is not None

    def _send(self, line: str) -> None:
        with self._lock:
            if self.proc is None or self.proc.poll() is not None:
                return
            try:
                self.proc.stdin.write((line + "\n").encode("utf-8"))
                self.proc.stdin.flush()
            except OSError:
                self.error = "speech process ended"

    # -- natural voice
    def use_cloud(self, key: str | None) -> None:
        """Speak with Gemini's natural voice while ``key`` is set (None = Windows voice only)."""
        self.cloud_key, self.cloud_error, self.cloud_retry_at = key, None, 0.0

    @property
    def natural(self) -> bool:
        """Gemini speaks. After an error (every voice model out of quota, offline...) the Windows voice
        fills in for CLOUD_RETRY seconds, then Gemini is tried again; only a bad key stops it for good."""
        if not self.cloud_key:
            return False
        return self.cloud_error is None or (self.cloud_retry_at is not None
                                            and time.monotonic() >= self.cloud_retry_at)

    @property
    def engine(self) -> str:
        return "Gemini natural voice" if self.natural else (self.name or "Windows voice")

    def _cloud_loop(self) -> None:
        while self.proc is not None or self._want is not None:
            self._wake.wait(0.5)
            self._wake.clear()
            job, self._want = self._want, None
            if job is None:
                continue
            seq, line = job
            wav = self._cache.get(line) or self._disk_get(line)
            if wav is None:
                try:
                    wav = self.cloud_speech(self.cloud_key, line)
                    self.cloud_error = None
                    self._disk_put(line, wav)
                except Exception as exc:  # noqa: BLE001 - quota, offline ... -> Windows voice
                    self.cloud_error = gemini.error_text(exc)
                    config.log_error("Gemini voice", exc)
                    bad_key = isinstance(exc, urllib.error.HTTPError) and exc.code in (400, 401, 403)
                    self.cloud_retry_at = None if bad_key else time.monotonic() + CLOUD_RETRY
                    if seq == self._seq and self.enabled:
                        self._send("SAY " + line)
                    continue
            self._cache[line] = wav
            while len(self._cache) > 40:
                self._cache.pop(next(iter(self._cache)))
            if seq != self._seq or not self.enabled:
                continue                          # a newer line (or Stop) came in while it was made
            self._tmp ^= 1
            path = os.path.join(tempfile.gettempdir(), f"asl_friend_voice_{os.getpid()}_{self._tmp}.wav")
            try:
                with open(path, "wb") as fh:
                    fh.write(wav)
            except OSError:
                self._send("SAY " + line)
                continue
            self._send("PLAY " + path)

    # -- audio kept on disk, so a line Gemini has spoken once never costs quota again
    def _cache_path(self, line: str):
        if self.cache_dir is None:
            return None
        voice = os.environ.get("GEMINI_VOICE") or gemini.TTS_VOICE
        key = hashlib.sha1(f"{voice}|{gemini.TTS_STYLE}|{line}".encode("utf-8")).hexdigest()
        return os.path.join(self.cache_dir, key + ".wav")

    def has_audio(self, line: str) -> bool:
        """True if Gemini's audio for ``line`` is already saved (in memory or on disk)."""
        path = self._cache_path(line)
        return line in self._cache or (path is not None and os.path.isfile(path))

    def _disk_get(self, line: str):
        path = self._cache_path(line)
        if path is None or not os.path.isfile(path):
            return None
        try:
            with open(path, "rb") as fh:
                wav = fh.read()
            os.utime(path)                        # recently used: pruned last
        except OSError:
            return None
        return wav if wav[:4] == b"RIFF" else None

    def _disk_put(self, line: str, wav: bytes) -> None:
        path = self._cache_path(line)
        if path is None or wav[:4] != b"RIFF":
            return
        try:
            os.makedirs(self.cache_dir, exist_ok=True)
            tmp = path + ".part"
            with open(tmp, "wb") as fh:
                fh.write(wav)
            os.replace(tmp, path)
            files = [os.path.join(self.cache_dir, f) for f in os.listdir(self.cache_dir) if f.endswith(".wav")]
            if len(files) > CACHE_FILES:
                files.sort(key=os.path.getmtime)
                for old in files[:len(files) - CACHE_FILES]:
                    os.remove(old)
        except OSError as exc:
            config.log_error("voice cache", exc)

    def say(self, text: str) -> bool:
        """Read ``text`` aloud (returns False if there was nothing to say or speech is off)."""
        line = speakable(text)
        if not line or not self.enabled or self.proc is None:
            return False
        self._seq += 1
        if self.natural or (self.cloud_key and self.has_audio(line)):   # saved lines need no quota
            self._send("STOP")
            self._want = (self._seq, line)
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(target=self._cloud_loop, daemon=True, name="voice-cloud")
                self._worker.start()
            self._wake.set()
            return True
        self._send("SAY " + line)
        return True

    def stop(self) -> None:
        self._seq += 1
        self._want = None
        self._send("STOP")

    def close(self) -> None:
        p, self.proc = self.proc, None
        if p is not None:
            try:
                p.stdin.close()
            except OSError:
                pass
            try:
                p.wait(timeout=2)
            except subprocess.TimeoutExpired:
                p.kill()
