#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Example client for using the local Kiro Gateway with Claude Opus 4.7."""

import json
import os
from pathlib import Path

import httpx
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

BASE_URL = os.getenv("KIRO_PROXY_BASE_URL", "http://127.0.0.1:8000")
API_KEY = os.getenv("KIRO_PROXY_API_KEY", "kiro-proxy-2026-4f3a9d2c7b1e")
MODEL = "claude-opus-4.7"

payload = {
    "model": MODEL,
    "messages": [
        {"role": "system", "content": "Ты — инженер-программист, отвечай кратко и по делу."},
        {"role": "user", "content": "Сделай короткий план для подключения Hero CLI к этому прокси и вызови модель Opus 4.7."},
    ],
    "max_tokens": 300,
    "temperature": 0.2,
}

headers = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json",
}

response = httpx.post(
    f"{BASE_URL}/v1/chat/completions",
    headers=headers,
    json=payload,
    timeout=60.0,
)

print(f"status={response.status_code}")
print(f"url={BASE_URL}")
print(f"model={MODEL}")

if response.status_code != 200:
    print(response.text)
    raise SystemExit(response.status_code)

body = response.json()
assistant_text = body["choices"][0]["message"]["content"].strip()
print("reply=" + assistant_text.replace("\n", " ")[:600])
