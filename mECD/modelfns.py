import numpy as np
import scipy.special
import itertools

# =============================================================================
class ModelFns:

    def __init__(self, parameters):
   
        # store all parameters
        self.parameters = parameters
        # additionally parse model parameters
        self.modelname = parameters.modelname
        self.configname = parameters.configname

        self.Nd = parameters.Nd
        self.NQ = parameters.NQ

        Nd = self.Nd
        NQ = self.NQ

        self.omega0 = parameters.omega0
        if isinstance(self.omega0, float) or isinstance(self.omega0, int):
            self.omega0 = np.array([self.omega0])
        else:
            self.omega0 = np.array(self.omega0)

        self.ed = np.zeros(Nd)
        for jd in range(Nd):
            self.ed[jd] = getattr(parameters, 'ed' + str(jd+1))

        self.kd = np.zeros((Nd, NQ))
        self.cd = np.zeros_like(self.kd)
        for jd in range(Nd):
            self.kd[jd] = np.array(getattr(parameters, 'kd' + str(jd+1)))
            self.cd[jd] = np.array(getattr(parameters, 'cd' + str(jd+1)))

        self.lambdad = np.zeros((Nd,Nd,NQ))
        for jd in range(Nd-1):
            for kd in range(jd+1,Nd):
                self.lambdad[jd,kd] = np.array(getattr(parameters, 'lambdad' + str(jd+1) + str(kd+1)))

        self.gam_a = parameters.gam_a
        if isinstance(self.gam_a, float) or isinstance(self.gam_a, int):
            self.gam_a = np.array([self.gam_a])
        else:
            self.gam_a = np.array(self.gam_a)
        self.gam_l = parameters.gam_l
        if isinstance(self.gam_l, float) or isinstance(self.gam_l, int):
            self.gam_l = np.array([self.gam_l])
        else:
            self.gam_l = np.array(self.gam_l)

        self.gam_b = parameters.gam_b
        if isinstance(self.gam_b, float) or isinstance(self.gam_b, int):
            self.gam_b = np.array([self.gam_b])
        else:
            self.gam_b = np.array(self.gam_b)

        # atomic units
        #self.gam_a = self.gam_a * self.phys_h0**(0.5 + self.gam_l)

        self.Nin = parameters.Nin
        if isinstance(self.Nin, int):
            self.Nin = np.array([self.Nin])

        self.Nfi = parameters.Nfi
        if isinstance(self.Nfi, int):
            self.Nfi = np.array([self.Nfi])

        self.is_gamma_const = parameters.is_gamma_const
        self.use_cdelta = parameters.use_cdelta

        # use implementation of delta integral in python or C
        if self.use_cdelta:
            try:
                cdelta = CDeltaLib()
            except OSError:
                print('libdelta.so not found, using Python implementation of delta integral.')
                self.use_cdelta = False
        if self.use_cdelta:
            self.delta_int = cdelta.delta_int
            self.delta_int_vect = cdelta.delta_int_vect
        else:
            self.delta_int = pydelta_int
            self.delta_int_vect = pydelta_int_vect

        
        #import pdb; pdb.set_trace()


    def __str__(self):

        print('-' * 80)
        print('ModelParams: Nonlocal model based on parameters in "{}".'.format(self.configname))
        print('-' * 80)

        print('Nd = ', self.Nd)
        print('NQ = ', self.NQ)
        print('omega0[1:NQ] = ', self.omega0)
        print('kd[1:Nd,1:NQ] = ')
        print(self.kd)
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

        print('initial states:')
        print(self.in_states())
        print('final states:')
        print(self.fi_states())

        return '*' * 80


    def V0(self, Qs):
        '''
        Neutral potential
        '''

        if isinstance(Qs, float) or isinstance(Qs, int):
            Qs = np.array([Qs])

        v = 0.0
        for iq in range(self.NQ):
            v += 0.5 * self.omega0[iq] * Qs[iq]**2

        return v


    def E0(self, ns):
        '''
        Energy of vibrational states of neutral potential
        '''
    
        if isinstance(ns, float) or isinstance(ns, int):
            ns = np.array([ns])


        e = 0.0
        for iq in range(self.NQ):
            e += self.omega0[iq] * (ns[iq] + 0.5)

        return e


    def Vd(self, d, Qs):
        '''
        Discrete-state potential
        '''
       
        if isinstance(Qs, float) or isinstance(Qs, int):
            Qs = np.array([Qs])

        v = self.ed[d]
        for iq in range(self.NQ):
            v += self.cd[d,iq] * Qs[iq] + 0.5 * self.kd[d,iq] * Qs[iq]**2

        return v


    def omegad(self, d, iQ):
        '''
        Return frequency (energy level separation) of Vd in vibrational mode iQ, see docs.
        '''

        return np.sqrt(self.kd[d,iQ] * self.omega0[iQ])

    
    def Ed(self, d, ns):
        '''
        Return energy of vibrational states of discrete potential w.r.t. to V0
        '''
    
        if isinstance(ns, float) or isinstance(ns, int):
            ns = np.array([ns])
        
        e = self.Vd(d, self.Vd_min_pos(d))
        for iq in range(self.NQ):
            e += self.omegad(d,iq) * (ns[iq] + 0.5)

        return e


    def gamma(self, d, e):
        '''
        Gamma_d(e) = ad * (bd*e)^(ld+0.5) exp(-bd*e), d = 1,..., Nd, e = energy
        '''

        if e < 0.0:
            return 0.0
        else:
            alpha = self.gam_l[d] + 0.5
            be = self.gam_b[d] * e
            return self.gam_a[d] * be**alpha * np.exp(-be)


    def delta(self, d, e):
        '''
        Delta_d(E) = p.v./2pi int Gamma_d(e) /(E-e) de, d = 1,..., Nd
        '''

        alpha = self.gam_l[d] + 0.5
        a = self.gam_a[d]
        be = self.gam_b[d] * e
    
        return a * 0.5 / np.pi * self.delta_int(be, alpha, 1.0)


    def gamma_vect(self, d, energies):
        '''
        Vectorized version of Gamma_d(e) = ad * (bd*e)^(ld+0.5) exp(-bd*e), d = 1,..., Nd,
        e = energy from vector energies
        '''

        mask = energies > 0.0
        gammas = np.zeros_like(energies)
        
        a = self.gam_a[d]
        alpha = self.gam_l[d] + 0.5
        be = self.gam_b[d] * energies
        
        gammas[mask] = a * be[mask]**alpha * np.exp(-be[mask])

        return gammas


    def delta_vect(self, d, energies):
        '''
        Vectorized version of Delta_d(E) = p.v./2pi int Gamma_d(e) /(E-e) de, d = 1,..., Nd
        '''

        alpha = self.gam_l[d] + 0.5
        a = self.gam_a[d]
        be = self.gam_b[d] * energies
    
        return a * 0.5 / np.pi * self.delta_int_vect(be, alpha, 1.0)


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


    def in_states(self):
        '''
        Return all initial states of V0.
        '''

        return gen_all_vib_states(self.Nin)


    def fi_states(self):
        '''
        Return all final states of V0.
        '''

        return gen_all_vib_states(self.Nfi)


    def Vloc1d1D(self, Q, emin=-10.0, emax=12.0):

        eps = 1.0e-10
        v0 = self.V0(Q)
        vd = self.Vd(0, Q)
        vv = vd - v0
        
        f1 = vv - emin + self.delta(0, emin)
        f2 = vv - emax + self.delta(0, emax)
        if f1 * f2 > 0.0:
            print('ModelFns.Vloc1d1D: Error in bisection for Q = ', Q)

        while emax - emin > eps:
            e = 0.5 * (emin + emax)
            f = vv - e + self.delta(0, e)
            if f1 * f < 0.0:
                f2 = f
                emax = e
            else:
                f1 = f
                emin = e

        e_res = e
        gm = -0.5 * self.gamma(0, e_res)

        return v0 + e_res + 1j * gm


    def Vd_min_pos(self, d):
        '''
        Return Qs that correspond to the minimum of Vd.
        '''

        # position of minimum of parabola
        return -self.cd[d,:] / self.kd[d,:]


    def psi0(self, ns, Qs):
        '''
        Return wave function of vibrational state ns of V0 in
        natural units defined by V0.
        '''

        if isinstance(ns, float) or isinstance(ns, int):
            ns = np.array([ns])
        
        if isinstance(Qs, float) or isinstance(Qs, int):
            Qs = np.array([Qs])

        psi = 1.0
        for iq in range(self.NQ):
            psi *= lho_state_1D(ns[iq], Qs[iq])

        return psi


    def psid(self, d, ns, Qs):
        '''
        Return wave function of vibrational state ns of d-th Vd in oscillator
        units defined by V0, see docs.
        '''

        if isinstance(ns, float) or isinstance(ns, int):
            ns = np.array([ns])
        
        if isinstance(Qs, float) or isinstance(Qs, int):
            Qs = np.array([Qs])

        psi = 1.0
        shift = self.Vd_min_pos(d)
        for iq in range(self.NQ):
            q = np.sqrt(self.omegad(d, iq) / self.omega0[iq]) * Qs[iq]
            a = shift[iq]
            psi *= lho_state_1D(ns[iq], q - a)

        return psi
# *****************************************************************************

# =============================================================================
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
# *****************************************************************************
def gen_all_vib_states(max_ns):
    '''
    Return all tuples of size len(max_ns), each element can be from interval 
    [0,max_ns[i]], i = 1, len(max_ns).
    Example: max_ns = [1,1], then return [(0,0), (0,1), (1,0), (1,1)]
    '''

    iterables = []
    for ni in range(len(max_ns)):
        iterables.append([i for i in range(max_ns[ni]+1)])

    return list(itertools.product(*iterables))


def lho_state_1D(n,Q):
    '''
    Return wave function of vibrational state n of LHO in its natural units.
    '''

    norm = 1.0 / np.sqrt(2.0**n * np.math.factorial(n) * np.sqrt(np.pi))
    Hn = scipy.special.hermite(n)

    return norm * Hn(Q) * np.exp(-0.5 * Q**2)


