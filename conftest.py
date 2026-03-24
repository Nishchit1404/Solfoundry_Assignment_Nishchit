"""Root conftest: load env vars before any test module is imported."""
from dotenv import load_dotenv
import os

# Load .env if it exists, fall back to .env.example
if os.path.exists(".env"):
    load_dotenv(".env")
else:
    load_dotenv(".env.example")
