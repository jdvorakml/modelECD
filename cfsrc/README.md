To build extension run here:
python setup.py build_ext --inplace

then rename libdelta... to libdelta.so and move it to ~/.local/lib

or compile by gcc
gcc -O3 -shared -fPIC -o libdelta.so delta.c -lm -lc
and then move to ~/.local/lib
