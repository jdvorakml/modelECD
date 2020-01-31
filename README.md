Model of nuclear dynamics of vibrational excitations proposed by
 H. Estrada, L. S. Cederbaum, and W. Domcke, Vibronic coupling of
 short-lived resonances, J. Chem. Phys. 84, 152 (1986)

- general number of discrete states (nd) and vibrational modes (nQ)

build & install:

python setup.py build
python setup.py install --user
python -m pip uninstall mECD

create tar.gz
python setup.py sdist

libdelta.so has to be located in search paths (e.g. in ~/.local/lib)

profiling:

in modelECD dir:
python -m cProfile -o prof mECD/app.py
