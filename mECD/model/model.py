'''
Module for defining nonlocal model - potentials V0, Vd, gamma, delta...
'''

import numpy as np

# =============================================================================
class Model():

    '''
    Return functions of nonlocal model for given parameters in
    Config "parameters".

    Parameters:
        parameters - instance of class Config()

    '''

    def __init__(self, parameters):

        self.configname = parameters.configname
        self.phys_h0 = parameters.phys_h0
        self.nd = parameters.nd
        self.nQ = parameters.nQ
        nd = self.nd
        nQ = self.nQ

        self.omega0 = np.array(parameters.omega0)
        self.ed = np.array(parameters.ed)
        self.omegad = np.zeros((nd, nQ))
        self.cd = np.zeros_like(self.omegad)
        for jd in range(nd):
            self.omegad[jd] = np.array(getattr(parameters, 'omegad' + str(jd+1)))
            self.cd[jd] = np.array(getattr(parameters, 'cd' + str(jd+1)))

        self.lambdad = np.zeros((nd,nd,nQ))
        for jd in range(nd-1):
            for kd in range(jd+1,nd):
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
            self.cdelta_init()
        else:
            self.delta_int = pydelta_int

        # print parameters
        self.__str__()


    def __str__(self):

        print('-' * 80)
        print('Model: Nonlocal model based on parameters in "{}".'.format(self.configname))
        print('-' * 80)

        print('nd = ', self.nd)
        print('nQ = ', self.nQ)
        print('omega0[1:nQ] = ', self.omega0)
        print('omegad[1:nd,1:nQ] = ')
        print(self.omegad)
        print()
        print('ed[1:nd] = ', self.ed)
        print('cd[1:nd,1:nQ] = ')
        print(self.cd)
        print()
        for iq in range(self.nQ):
            print('lambdad[1:nd,1:nd,Q=' + str(iq+1) + '] = ')
            print(self.lambdad[:,:,iq])
            print()

        print('gam_a[1:nd] = ', self.gam_a)
        print('gam_l[1:nd] = ', self.gam_l)
        print('gam_b[1:nd] = ', self.gam_b)

        print('*' * 80)


    def V0(self, Qs):
        '''
        Neutral potential
        '''

        v = 0.0
        for iq in range(self.nQ):
            v += 0.5 * self.omega0[iq] * Qs[iq]**2

        return v


    def E0(self, ns):
        '''
        Energy of vibrational states of neutral potential
        '''

        e = 0.0
        for iq in range(self.nQ):
            e += self.omega0[iq] * (ns[iq] + 0.5)

        return e


    def Vd(self, d, Qs):
        '''
        Discrete-state potential
        '''
       
        v = self.ed[d]
        for iq in range(self.nQ):
            v += self.cd[d,iq] * Qs[iq] + 0.5 * self.omegad[d,iq] * Qs[iq]**2

        return v

    
    def gamma(self, d, e):
        '''
        Gamma(E)
        '''

        if e < 0.0:
            return 0.0
        else:

            alpha = self.gam_l[d] + 0.5
            return self.gam_a[d] * e**alpha * np.exp(-self.gam_b[d] * e)


    def delta(self, d, e):
        '''
        Delta(E) = p.v./2pi int Gamma(e) /(E-e) de
        '''

        alpha = self.gam_l[d] + 0.5
        a = self.gam_a[d]
        b = self.gam_b[d]
    
        return a * 0.5 / np.pi * self.delta_int(e, alpha, b)


    def cdelta_init(self):

        import ctypes
        import os
        import glob

        filepath = os.path.realpath(__file__)
        libdir = os.path.abspath(os.path.join(filepath, '../../cfsrc'))
        libfile = glob.glob(os.path.join(libdir, 'libdelta*.so'))[0]
        lib = ctypes.CDLL(libfile)
        self.delta_int = lib.delta_int
        self.delta_int.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double]
        self.delta_int.restype = ctypes.c_double


    def F(self, d, e):
        '''
        F(E) = Delta(E) - i/2 Gamma(E)
        '''
       
        # if gamma is energy independent than assume delta = 0
        if self.is_gamma_const:
            return complex(0.0, - 0.5 * self.gamma(d, e)) 
        else:
            return complex(self.delta(d, e), - 0.5 * self.gamma(d, e)) 


    def pydelta_int(e, alpha, beta):
        '''
        Calculates the integral p.v. int_0^{infty} x^alpha e^{-beta*e} / (E-x) dx.
        See Domcke and Mundel, J Phys B 18(22), 4491 (1985).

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
