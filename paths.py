"""Folders used by the scripts, located relative to this file."""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")          # input CSV files (not included, see README.md)
RESULTS = os.path.join(HERE, "results")    # intermediate results of the analyses
OUTPUT = os.path.join(HERE, "output")      # figures, tables and numbers.tex
