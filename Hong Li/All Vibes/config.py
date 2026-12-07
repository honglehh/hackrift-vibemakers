"""Central configuration for the ASL fingerspelling game."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "asl_game.db"
MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"
CLASSIFIER_PATH = MODELS_DIR / "asl_classifier.joblib"
CALIBRATION_CSV = DATA_DIR / "calibration.csv"
EXTERNAL_CSV_DIR = DATA_DIR / "external"

# MediaPipe Tasks hand model (downloaded once on first run if missing).
HAND_MODEL_PATH = MODELS_DIR / "hand_landmarker.task"
HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)

# ---- Camera -----------------------------------------------------------------
CAMERA_INDEX = 0
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
# Mirror frames into a selfie view before tracking. Shared by game.py and
# calibrate.py so recordings and gameplay always see the same orientation.
FLIP_CAMERA = False
# MediaPipe labels left/right correctly only on a mirrored image, so when the
# frame is NOT flipped the label is corrected automatically (see tracker.py).
# SWAP_HANDEDNESS is an extra manual swap on top, for cameras whose driver
# already mirrors. Toggle with I in game.py / calibrate.py; the camera view
# shows the detected hand, which must match the hand you're really using
# (otherwise the game expects the back of your hand). The I key saves its
# choice to user_settings.json, which overrides this default.
SWAP_HANDEDNESS = False

# ---- Developer tools ---------------------------------------------------------
# Dev mode (F12 in game, or `game.py --dev`) records your own samples per
# letter, edits/clears them, sets the reference hand, and retrains in-game.
# RELEASE BUILDS: set this to False. F12 / --dev / calibrate.py are then
# disabled and the dev panel cannot be opened. Ship asl_game.db and
# models/asl_classifier.joblib trained with your recordings.
DEV_TOOLS_AVAILABLE = True
DEV_SAMPLES_PER_LETTER = 60   # frames captured per R press (~2 s)
DEV_SAMPLES_NONE = 240        # frames captured for the NONE class

SETTINGS_PATH = ROOT / "user_settings.json"


def _load_user_settings():
    import json
    global SWAP_HANDEDNESS
    try:
        data = json.loads(SETTINGS_PATH.read_text())
        SWAP_HANDEDNESS = bool(data.get("swap_handedness", SWAP_HANDEDNESS))
    except (OSError, ValueError):
        pass


def save_user_settings():
    import json
    SETTINGS_PATH.write_text(json.dumps({"swap_handedness": SWAP_HANDEDNESS}, indent=2))

# ---- Recognition: strict rejection ------------------------------------------
CONFIDENCE_THRESHOLD = 0.85   # top-1 probability must be >= this ...
MARGIN_THRESHOLD = 0.25       # ... and beat top-2 by at least this much
SMOOTHING_FRAMES = 5          # probabilities are averaged over this many frames
NONE_LABEL = "NONE"

# ---- Dynamic letters (J, Z) --------------------------------------------------
DYNAMIC_BUFFER_FRAMES = 30    # ~1 s at 30 fps
DYNAMIC_MIN_FRAMES = 12       # shortest window that can count as a stroke
DYNAMIC_MIN_PATH = 0.9        # minimum path length, in hand-size units
DYNAMIC_MATCH_THRESHOLD = 0.60  # template similarity (0..1) needed to accept
DYNAMIC_HANDSHAPE_RATIO = 0.6   # share of window frames with correct handshape

# ---- Gameplay ----------------------------------------------------------------
HOLD_SECONDS = 0.7            # hold the correct sign this long to advance
COOLDOWN_SECONDS = 0.35       # pause after a letter before the next can fill
STRUGGLE_SECONDS = 5.0        # show coaching tip after this long on a letter
POINTS_PER_LETTER = 10
WORD_BONUS_PER_LETTER = 5


_load_user_settings()
