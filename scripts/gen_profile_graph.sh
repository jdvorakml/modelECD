#!/bin/bash

# This script generates profile graph using gprof2dot (see https://github.com/jrfonseca/gprof2dot)
# from Python cProfile output (python -m cProfile -o profile.cprof main.py)

# First argument of command line = profile file
# Second argument = name of output file

gprof2dot -f pstats $1 | dot -Tpng -o $2.png
