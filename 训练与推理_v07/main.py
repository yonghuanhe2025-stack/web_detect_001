# -*- coding: utf-8 -*-
"""Entry point for Windows users.

Run:
    python main.py

This script ensures the project root is on sys.path and then starts the PyQt UI.
"""
import os
import sys

ROOT = os.path.abspath(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.main import main

if __name__ == "__main__":
    main()
