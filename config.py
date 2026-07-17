# config.py

import os
from dotenv import load_dotenv

load_dotenv()

# --- Secrets — from .env, never hardcoded, never committed ---
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

# --- Model — env-overridable (borderline case: arguably deployment-specific
#     if you ever wanted a cheaper/faster model in one environment) ---
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")  # flash, not pro — free-tier friendly

# --- Tuning knobs — plain constants, edit directly, no .env involvement ---
MAX_ITERATIONS = 5                       # revisit after testing real token/rate-limit behavior
DEPOSIT_RATIO_FLAG_THRESHOLD = 6.0       # deposit > 6x rent gets flagged
LOCKIN_MONTHS_FLAG_THRESHOLD = 12        # lock-in > 12mo gets flagged

# --- Checkpointer ---
CHECKPOINT_DB_PATH = os.getenv("CHECKPOINT_DB_PATH", "pakkaghar_checkpoints.sqlite")
