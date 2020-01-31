#include <math.h>

double delta_int(double E, double alpha, double beta);
void delta_int_vect(double * energies, int ne, double alpha, double beta, double * deltas);

// P\int_0^\infty \frac{ x^\alpha e^{-\beta x} }{ E - x } dx
double delta_int(double E, double alpha, double beta) {
    double gal = tgamma(alpha);
    double piosin = M_PI / sin(alpha * M_PI);
    double z = E * beta;
    if (z > -5.) {
        double pp = - alpha;
        double hlp = 1;
        for (int i = 1; i <= 200; ++i) {
            pp = pp * z / i;
            double pp2 = pp / (i - alpha);
            hlp += pp2;
            if (fabs(pp2 / hlp) < 1e-10) break;
        }
        hlp *= gal / pow(beta, alpha);

        if (z > 0.) {
            hlp = pow(E, alpha) * piosin * cos(alpha * M_PI) - hlp;
        } else {
            hlp = pow(-E, alpha) * piosin - hlp;
        }

        return exp(-z) * hlp;
    }
    else {
        double hlp = 0;
        for (int i = 6; i > 0; --i) {
            hlp = (i + alpha) / (1. + i / (hlp - z));
        }
        hlp = 1. / (hlp - z);
        return -hlp * alpha * gal / pow(beta, alpha);
    }
}


// vectorized version of delta_int
void delta_int_vect(double * energies, int ne, double alpha, double beta, double * deltas){
    double e, d;    

    for (int i = 0; i < ne; i++){
        e = energies[i];
        d = delta_int(e, alpha, beta);
        deltas[i] = d;
    }
}
