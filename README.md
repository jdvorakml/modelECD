# modelECD

Cross sections for vibrational excitation of molecules by electron impact in the
model of vibronically coupled short-lived states by H. Estrada, L. S. Cederbaum
and W. Domcke, [J. Chem. Phys. 84, 152 (1986)](https://doi.org/10.1063/1.450165),
for any number of discrete states and vibrational modes. Notes on the model and
its matrix elements are in [docs/model/model.pdf](docs/model/model.pdf).

## Install

    pip install .

Optionally, build the C version of the Δ(E) integral (faster for larger models;
otherwise a Python version is used) and put `libdelta.so` on `LD_LIBRARY_PATH`:

    gcc -O3 -shared -fPIC -o libdelta.so cfsrc/delta.c -lm

## Run

    cd examples/ECD_examples/fig4
    python -m mECD -f config.ini

Results are written to `output/test/cross_sections`. The examples reproduce
Figs. 4–7 of the paper; reference results are in each example's `cross_sections`.

## License

[MIT](LICENSE)
