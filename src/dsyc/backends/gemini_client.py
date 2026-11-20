"""Construct the google-genai client from the model config (Vertex AI or Gemini API)."""

from __future__ import annotations

import os

from dotenv import load_dotenv
from google import genai


def make_client(model_cfg: dict) -> genai.Client:
    load_dotenv()
    if model_cfg.get("platform") == "vertex":
        project = os.environ.get("GOOGLE_CLOUD_PROJECT")
        if not project:
            raise RuntimeError("Set GOOGLE_CLOUD_PROJECT in .env (see README)")
        return genai.Client(vertexai=True, project=project, location=model_cfg["location"])
    return genai.Client(api_key=os.environ["GEMINI_API_KEY"])
