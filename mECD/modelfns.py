import numpy as np
import scipy.special

class ModelFns:

    def __init__(self, parameters):

        # store relevant parameters
        self.configname = parameters.configname
        self.phys_h0 = parameters.phys_h0

        self.Nd = parameters.Nd
        self.NQ = parameters.NQ

        Nd = self.Nd
        NQ = self.NQ

        self.omega0 = parameters.omega0
        if isinstance(self.omega0, float) or isinstance(self.omega0, int):
            self.omega0 = np.array([self.omega0])
        self.ed = np.zeros(Nd)
        for jd in range(Nd):
            self.ed[jd] = getattr(parameters, 'ed' + str(jd+1))

        self.omegad = np.zeros((Nd, NQ))
        self.cd = np.zeros_like(self.omegad)
        for jd in range(Nd):
            self.omegad[jd] = np.array(getattr(parameters, 'omegad' + str(jd+1)))
            self.cd[jd] = np.array(getattr(parameters, 'cd' + str(jd+1)))

        self.lambdad = np.zeros((Nd,Nd,NQ))
        for jd in range(Nd-1):
            for kd in range(jd+1,Nd):
                self.lambdad[jd,kd] = np.array(getattr(parameters, 'lambdad' + str(jd+1) + str(kd+1)))

        self.gam_a = np.array(parameters.gam_a)
        self.gam_l = np.array(parameters.gam_l)
        self.gam_b = np.array(parameters.gam_b)
        # atomic units
        self.gam_a = self.gam_a * self.phys_h0**(0.5 + self.gam_l)

        self.is_gamma_const = parameters.is_gamma_const
        self.use_cdelta = parameters.use_cdelta

        # use implementation of delta integral in python or C
        if self.use_cdelta:
            cdelta = CDeltaLib()
            self.delta_int = cdelta.delta_int
            self.delta_int_vect = cdelta.delta_int_vect
        else:
            self.delta_int = pydelta_int
            self.delta_int_vect = pydelta_int_vect


    def __str__(self):

        print('-' * 80)
        print('ModelParams: Nonlocal model based on parameters in "{}".'.format(self.configname))
        print('-' * 80)

        print('Nd = ', self.Nd)
        print('NQ = ', self.NQ)
        print('omega0[1:NQ] = ', self.omega0)
        print('omegad[1:Nd,1:NQ] = ')
        print(self.omegad)
        print()
        print('ed[1:Nd] = ', self.ed)
        print('cd[1:Nd,1:NQ] = ')
        print(self.cd)
        print()
        for iq in range(self.NQ):
            print('lambdad[1:Nd,1:Nd,Q=' + str(iq+1) + '] = ')
            print(self.lambdad[:,:,iq])
            print()

        print('gam_a[1:Nd] = ', self.gam_a)
        print('gam_l[1:Nd] = ', self.gam_l)
        print('gam_b[1:Nd] = ', self.gam_b)

        return '*' * 80


    def V0(self, Qs):
        '''
        Neutral potential
        '''

        v = 0.0
        for iq in range(self.NQ):
            v += 0.5 * self.omega0[iq] * Qs[iq]**2

        return v


    def E0(self, ns):
        '''
        Energy of vibrational states of neutral potential
        '''

        e = 0.0
        for iq in range(self.NQ):
            e += self.omega0[iq] * (ns[iq] + 0.5)

        return e


    def Vd(self, d, Qs):
        '''
        Discrete-state potential
        '''
       
        v = self.ed[d]
        for iq in range(self.NQ):
            v += self.cd[d,iq] * Qs[iq] + 0.5 * self.omegad[d,iq] * Qs[iq]**2

        return v

    
    def gamma(self, d, e):
        '''
        Gamma_d(e) = ad * e^(ld+0.5) exp(-bd*e), d = 1,..., Nd, e = energy
        '''

        if e < 0.0:
            return 0.0
        else:
            alpha = self.gam_l[d] + 0.5
            return self.gam_a[d] * e**alpha * np.exp(-self.gam_b[d] * e)


    def delta(self, d, e):
        '''
        Delta_d(E) = p.v./2pi int Gamma_d(e) /(E-e) de, d = 1,..., Nd
        '''

        alpha = self.gam_l[d] + 0.5
        a = self.gam_a[d]
        b = self.gam_b[d]
    
        return a * 0.5 / np.pi * self.delta_int(e, alpha, b)


    def gamma_vect(self, d, energies):
        '''
        Vectorized version of Gamma_d(e) = ad * e^(ld+0.5) exp(-bd*e), d = 1,..., Nd,
        e = energy from vector energies
        '''

        mask = energies > 0.0
        gammas = np.zeros_like(energies)
        
        a = self.gam_a[d]
        alpha = self.gam_l[d] + 0.5
        b = self.gam_b[d]
        
        gammas[mask] = a * energies[mask]**alpha * np.exp(-b * energies[mask])

        return gammas


    def delta_vect(self, d, energies):
        '''
        Vectorized version of Delta_d(E) = p.v./2pi int Gamma_d(e) /(E-e) de, d = 1,..., Nd
        '''

        alpha = self.gam_l[d] + 0.5
        a = self.gam_a[d]
        b = self.gam_b[d]
    
        return a * 0.5 / np.pi * self.delta_int_vect(energies, alpha, b)


    def F(self, d, e):
        '''
        F_d(E) = Delta_d(E) - i/2 Gamma_d(E), d = 1,..., Nd
        '''
       
        # if gamma is energy independent than assume delta = 0
        if self.is_gamma_const:
            return complex(0.0, - 0.5 * self.gamma(d, e)) 
        else:
            return complex(self.delta(d, e), - 0.5 * self.gamma(d, e)) 


    def F_vect(self, d, energies):
        '''
        Vectorized version of F_d(E) = Delta_d(E) - i/2 Gamma_d(E), d = 1,..., Nd

        '''

        # if gamma is energy independent than assume delta = 0
        if self.is_gamma_const:
            return - 0.5 * self.gamma_vect(d, energies) * 1j
        else:
            return self.delta_vect(d, energies) - 0.5 * self.gamma_vect(d, energies) * 1j

        

# *****************************************************************************
class CDeltaLib:

    def __init__(self):

        import ctypes

        lib = ctypes.CDLL('libdelta.so')
    
        self._delta_int = lib.delta_int
        self._delta_int.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double]
        self._delta_int.restype = ctypes.c_double

        self._delta_int_vect = lib.delta_int_vect
        self._delta_int_vect.argtypes = [np.ctypeslib.ndpointer(dtype=np.float64), ctypes.c_int, 
            ctypes.c_double, ctypes.c_double, np.ctypeslib.ndpointer(dtype=np.float64)]

    def delta_int(self, e, alpha, beta):

        return self._delta_int(e, alpha, beta)


    def delta_int_vect(self, energies, alpha, beta):

        deltas = np.zeros_like(energies)
        self._delta_int_vect(energies, len(energies), alpha, beta, deltas)

        return deltas


def pydelta_int_vect(energies, alpha, beta):

    dvect = np.vectorize(pydelta_int)

    return dvect(energies, alpha, beta)


def pydelta_int(e, alpha, beta):
    '''
    Calculates the integral p.v. int_0^{infty} x^alpha e^{-beta*e} / (E-x) dx.
    See Domcke aNd MuNdel, J Phys B 18(22), 4491 (1985).

    '''

    gam_alpha = scipy.special.gamma(alpha)
    ebeta = e * beta
    piOsin = np.pi / np.sin(np.pi * alpha)

    if ebeta > -5.0:
        hyp1f1 = scipy.special.hyp1f1(-alpha, 1.0-alpha, ebeta)
        val = gam_alpha * hyp1f1 / beta**alpha

        if ebeta > 0:
            val = e**alpha * piOsin * np.cos(np.pi * alpha) - val
        else:
            val = (-e)**alpha * piOsin - val

        return val * np.exp(-ebeta)

    else:
        val = 0.0
        for i in reversed(range(1, 7)):
            val = (i + alpha) / (1.0 + i / (val - ebeta))

        val = 1.0 / (val - ebeta)

        return -alpha * gam_alpha / beta**alpha * val


