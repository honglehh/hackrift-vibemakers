"""Central configuration for the ASL fingerspelling game."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"                 # database, layout, settings, recordings
ASSETS_DIR = ROOT / "assets"             # fonts
DB_PATH = DATA_DIR / "asl_game.db"
MODELS_DIR = ROOT / "models"
LAYOUT_PATH = DATA_DIR / "layout_config.json"
CLASSIFIER_PATH = MODELS_DIR / "asl_classifier.joblib"
CALIBRATION_CSV = DATA_DIR / "calibration.csv"
EXTERNAL_CSV_DIR = DATA_DIR / "external"

# MediaPipe Tasks hand model (downloaded once on first run if missing).
HAND_MODEL_PATH = MODELS_DIR / "hand_landmarker.task"
HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)

# MediaPipe face detector (BlazeFace short range, ~230 KB), downloaded on first
# use. Word signs use it to check WHERE a sign is made (forehead, chin, chest).
FACE_MODEL_PATH = MODELS_DIR / "blaze_face_short_range.tflite"
FACE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_detector/"
    "blaze_face_short_range/float16/latest/blaze_face_short_range.tflite"
)

# ---- Camera -----------------------------------------------------------------
CAMERA_INDEX = 0
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
# Mirror frames into a selfie view before tracking. Shared by game.py and
# calibrate.py so recordings and gameplay always see the same orientation.
FLIP_CAMERA = False
# Track both hands (two-handed word signs like HELP, SCHOOL, MORE). Letters are still read from
# one hand: the signing hand (asl/twohands.py). False = one hand only (a little faster).
TWO_HANDS = True
# Your signing (dominant) hand: "Right", "Left" or "auto" (learned from the hand you hold up alone).
SIGNING_HAND = "auto"
# MediaPipe labels left/right correctly only on a mirrored image, so when the
# frame is NOT flipped the label is corrected automatically (see tracker.py).
# Direction of J / Z strokes. Some webcam drivers already mirror the picture,
# which reverses the drawing direction. True = read strokes as they appear on
# screen (right for this machine's camera); False = assume an unmirrored
# camera and flip them. Toggle live with V in game.py (saved to
# user_settings.json): pick whichever lets you draw a normal Z, not a backwards one.
REVERSE_STROKES = True

# ---- Developer tools ---------------------------------------------------------
# Dev mode (F12 in game, or `game.py --dev`) records your own samples per
# letter, edits/clears them, sets the reference hand, and retrains in-game.
# RELEASE BUILDS: set this to False. F12 / --dev / calibrate.py are then
# disabled and the dev panel cannot be opened. Ship asl_game.db and
# models/asl_classifier.joblib trained with your recordings.
DEV_TOOLS_AVAILABLE = True
DEV_SAMPLES_PER_LETTER = 60   # frames captured per R press (~2 s)
DEV_SAMPLES_NONE = 240        # frames captured for the NONE class

SETTINGS_PATH = DATA_DIR / "user_settings.json"
PLAYER_NAME = "Player"        # remembered from the menu's name box
# How words are played: "spell" = fingerspell A-Z, "sign" = make the word's own
# ASL sign, "both" = spell it, then sign it. Chosen in the menu / T in Learn.
WORD_STYLES = ("spell", "sign", "both")
WORD_STYLE = "spell"
FRIEND_VOICE = True           # the Digital Friend reads its chat lines aloud (Voice button)
FRIEND_BRAIN = "auto"         # the Digital Friend's brain: "scripted", "gemini" or "auto" (Brain button)
FRIEND_FREE = True            # with Gemini: sign anything freely and the AI guesses (Signing button)
WORD_TRAINED = True           # word signs: use the trained templates + thresholds (asl/word_templates.npz)
LEARN_WORDS: list = []        # Learn: the words you picked to practise (P); empty = every word
THEME = "FESTIVAL"            # look of every screen: FESTIVAL, WINTER or AUTUMN (Settings > Theme)
THEME_CHOICES = ("FESTIVAL", "WINTER", "AUTUMN")


def _load_user_settings():
    import json
    global REVERSE_STROKES, PLAYER_NAME, WORD_STYLE, FRIEND_VOICE, FRIEND_BRAIN, FRIEND_FREE, LEARN_WORDS, THEME
    try:
        data = json.loads(SETTINGS_PATH.read_text())
        words = data.get("learn_words", [])
        LEARN_WORDS = [str(w) for w in words][:200] if isinstance(words, list) else []
        style = data.get("word_style", WORD_STYLE)
        WORD_STYLE = style if style in WORD_STYLES else WORD_STYLE
        REVERSE_STROKES = bool(data.get("reverse_strokes", REVERSE_STROKES))
        PLAYER_NAME = str(data.get("player_name", PLAYER_NAME))[:16] or PLAYER_NAME
        FRIEND_VOICE = bool(data.get("friend_voice", FRIEND_VOICE))
        FRIEND_FREE = bool(data.get("friend_free", FRIEND_FREE))
        if str(data.get("theme", "")).upper() in THEME_CHOICES:
            THEME = str(data["theme"]).upper()
        if data.get("friend_brain") in ("auto", "scripted", "gemini"):
            FRIEND_BRAIN = data["friend_brain"]
    except (OSError, ValueError):
        pass


def save_user_settings():
    import json
    SETTINGS_PATH.write_text(json.dumps({"reverse_strokes": REVERSE_STROKES,
                                         "word_style": WORD_STYLE,
                                         "player_name": PLAYER_NAME,
                                         "friend_voice": FRIEND_VOICE, "friend_brain": FRIEND_BRAIN,
                                         "friend_free": FRIEND_FREE, "theme": THEME,
                                         "learn_words": list(LEARN_WORDS)}, indent=2))

# ---- Recognition: strict rejection ------------------------------------------
CONFIDENCE_THRESHOLD = 0.7   # top-1 probability must be >= this ...
MARGIN_THRESHOLD = 0.15       # ... and beat top-2 by at least this much
SMOOTHING_FRAMES = 5          # probabilities are averaged over this many frames
NONE_LABEL = "NONE"

# ---- Dynamic letters (J, Z) --------------------------------------------------
# Drawing only starts once the letter's handshape (index pointing for Z, pinky
# up for J) is held fairly still for DYNAMIC_ARM_SECONDS. A fist or the motion
# of raising your hand never starts a stroke.
DYNAMIC_ARM_SECONDS = 0.35    # hold the pointing shape this long to start drawing
DYNAMIC_ARM_STILLNESS = 0.35  # max fingertip drift while arming (hand-size units)
DYNAMIC_GRACE_SECONDS = 0.4   # handshape/tracking may drop out this long mid-stroke
DYNAMIC_MAX_STROKE_SECONDS = 6.0  # no rush: a stroke can take up to this long
DYNAMIC_MIN_FRAMES = 8        # shortest stroke (frames) that can count
DYNAMIC_MIN_PATH = 0.7        # minimum path length, in hand-size units
DYNAMIC_MATCH_THRESHOLD = 0.50  # template similarity (0..1) needed to accept

# ---- Gameplay ----------------------------------------------------------------
HOLD_SECONDS = 0.5            # hold the correct sign this long to advance
COOLDOWN_SECONDS = 0.35       # pause after a letter before the next can fill
STRUGGLE_SECONDS = 5.0        # show coaching tip after this long on a letter
POINTS_PER_LETTER = 10
WORD_BONUS_PER_LETTER = 5


_load_user_settings()


# ---- error log ---------------------------------------------------------------------------------
_LOGGED: set = set()


def log_error(where: str, exc: BaseException, trace: bool = False) -> None:
    """Note a caught error on the terminal (stderr), once per distinct message, so problems that the
    game works around (no face model, a window gone, a brain bug...) still leave a trace to debug
    from. ``trace``: print the full traceback (for real crashes the menu recovers from)."""
    import sys
    import traceback
    msg = f"[{where}] {type(exc).__name__}: {exc}"
    if msg in _LOGGED:
        return
    _LOGGED.add(msg)
    if len(_LOGGED) > 500:
        _LOGGED.clear()
    if trace:
        msg += "\n" + "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)).rstrip()
    print(msg, file=sys.stderr, flush=True)
