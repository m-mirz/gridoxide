#!/usr/bin/env python3
"""Command line of `gridoxide.matpower`, whose docstring explains the conversion
from a MATPOWER case (`.mat` or `.m`) to PGM-format JSON.

Usage: python3 matpower_to_pgm.py <input.mat-or-.m> <output.json>
"""
from gridoxide.matpower import convert, load_mpc, main, parse_matpower_m  # noqa: F401

if __name__ == "__main__":
    main()
