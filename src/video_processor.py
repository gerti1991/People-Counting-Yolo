#!/usr/bin/env python3
"""
Video Processing Module (unified)

This module re-exports the canonical implementations from models/model.py
to keep tests and the app using the same logic without duplication.
"""

from models.model import get_model, process_video  # re-export
