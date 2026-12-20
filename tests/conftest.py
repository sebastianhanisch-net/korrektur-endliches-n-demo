"""Gemeinsame Einrichtung: der Wurzelordner steht im Importpfad; eine Einheit wird jeweils an einer von Hand gerechneten Mini-Instanz geprüft
(DEMO-PLAYBOOK §1b): N = 2 und N = 3 (Handrechnung in tests/test_algorithm.py), keine Zufallsinstanz."""

import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
