"""Wrapper to run training with full error capture."""
import sys
import os
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from training.train import run_training
    run_training()
except Exception as e:
    traceback.print_exc()
    input("\nPress Enter to exit...")
