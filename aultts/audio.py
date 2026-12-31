#!/usr/bin/env python3
"""Audio frame-grid constants for the Python inference pipeline."""
from __future__ import annotations

# 24 kHz mono; NFFT 1024 with Hann window, hop 512 (50% overlap).
SR = 24000
NFFT = 1024
HOP = 512
N_BINS = NFFT // 2 + 1
