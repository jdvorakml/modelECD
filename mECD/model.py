import numpy as np
import scipy.sparse.linalg
import scipy.integrate
import mECD.modelfns as modelfns
import mECD.hamiltonian as hamiltonian

# =============================================================================
class Model():

    def __init__(self, parameters):

        self.modelfns = modelfns.ModelFns(parameters)
        print(self.modelfns)

        self.Nd = self.modelfns.Nd
        self.NQ = self.modelfns.NQ
        self.Nb = parameters.Nb
        if isinstance(self.Nb, float) or isinstance(self.Nb, int):
            self.Nb = np.array([self.Nb])
        else:
            self.Nb = np.array(self.Nb)

        self.N = np.prod(self.Nb)
        
        self.ham = hamiltonian.Hamiltonian(self.modelfns, parameters)
        print(self.ham)
        
        m = self.ham.H.toarray().real

        #np.savetxt('diag.dt', m.diagonal(), fmt='%.5f')
        #np.savetxt('diag1.dt', m.diagonal(1), fmt='%.5f')
        #np.savetxt('diag2.dt', m.diagonal(2), fmt='%.5f')
        #np.savetxt('ham.dt', self.ham.H.toarray().real, fmt='%.5f')

        if parameters.plot_H:
            E = 0.1
            self.ham.plot_matrix(self.ham.get_A(E).real, 'Real part of E - Heff, E = 0.1')
            self.ham.plot_matrix(self.ham.get_A(E).imag, 'Imag part of E - Heff, E = 0.1')

        # choose solve method
        self._init_solve(parameters.method)

        self._are_overlaps_calc = False


    def VEcs(self, el_energy, Nin):
        '''
        Return VE cross sections for all final vibrational states and 
        incident electron energy el_energy and initial vibrational state Nin.
        '''

        total_energy = el_energy + self.modelfns.E0(Nin)
        e_in = el_energy
       
        # Gamma_d(e_in)
        gam_in = np.zeros(self.Nd, dtype=float)
        for jd in range(self.Nd):
            gam_in[jd] = self.modelfns.gamma(jd, e_in)
        
        # solve Ax = b with A = E - Heff for all right-hand sides b
        A = self.ham.get_A(total_energy)
        b = self._gen_bs(Nin)
        Xsol = self.solve(A, b)

        X = np.zeros(b.shape, dtype=complex)
        if self.Nd == 1:
            X[:,0] = Xsol
        else:
            X = Xsol

        # get all final states
        fi_states = self.modelfns.fi_states()
        Nf = len(fi_states)
        fi_inds = self._gen_state_inds(fi_states)

        # calculate partial cross sections 
        partial_cs = np.zeros((self.Nd, self.Nd, Nf), dtype=float)
        for jfi in range(Nf):

            e_fi = total_energy - self.modelfns.E0(fi_states[jfi])
            for fd in range(self.Nd):

                gam_fi = self.modelfns.gamma(fd, e_fi)
                ind = fi_inds[jfi] + fd * self.N
                for jd in range(self.Nd):
                    partial_cs[fd,jd,jfi] = gam_fi * gam_in[jd] * np.abs(X[ind,jd])**2
        
        cs = 0.5 * np.pi / e_in * np.sum(partial_cs, axis=(0,1))

        return fi_states, cs

    
    def VEcs_mBorn1(self, el_energy, Nin):
        '''
        Return VE cross sections in first modified Born approximation for Hd and En -> En + F
        for all final vibrational states and incident electron energy el_energy and initial
        vibrational state Nin.
        '''

        if self.NQ > 1 or self.Nd > 1:
            print('Model.VEcs_d_approx: not implemented for NQ > 1 or Nd > 1')
            return

        if not self._are_overlaps_calc:
            self._calc_overlaps()

        fi_overlaps = self.fi_overlaps
        in_overlaps = self.in_overlaps
        fi_nmax = self.fi_nmax
        d_energies = self.d_energies
        
        if in_overlaps.shape[0] > 1:
            print('Model.VEcs_mBorn1: not implemented for multiple initial states...')

        total_energy = el_energy + self.modelfns.E0(Nin)
        e_in = el_energy
        nmax = np.max(fi_nmax)
        fi_states = self.modelfns.fi_states()
        Nf = len(fi_states)

        # Gamma_d(e_in)
        gam_in = self.modelfns.gamma(0, e_in)
       
        # calculate partial cross sections 
        cs = np.zeros(Nf, dtype=float)
        for jfi in range(Nf):
            partial_cs = 0.0
            for i in range(fi_nmax[jfi]):
                de = self.modelfns.F(0, e_in)
                efactor = 1.0 / (total_energy - d_energies[i] - de)
                partial_cs += efactor * fi_overlaps[jfi,i] * in_overlaps[0,i]

            e_fi = total_energy - self.modelfns.E0(fi_states[jfi])
            gam_fi = self.modelfns.gamma(0, e_fi)
            cs[jfi] = 0.5 * np.pi / e_in * gam_fi * gam_in * np.abs(partial_cs)**2
        
        return fi_states, cs


    def VEcs_mBorn2(self, el_energy, Nin):
        '''
        Return VE cross sections in second modified Born approximation for Hd and En -> En + F
        for all final vibrational states and incident electron energy el_energy and initial
        vibrational state Nin.
        '''

        if self.NQ > 1 or self.Nd > 1:
            print('Model.VEcs_mBorn2: not implemented for NQ > 1 or Nd > 1')
            return

        if not self._are_overlaps_calc:
            self._calc_overlaps()

        fi_overlaps = self.fi_overlaps
        in_overlaps = self.in_overlaps
        fi_nmax = self.fi_nmax
        d_energies = self.d_energies
        
        if in_overlaps.shape[0] > 1:
            print('Model.VEcs_d_approx: not implemented for multiple initial states...')

        total_energy = el_energy + self.modelfns.E0(Nin)
        e_in = el_energy
        nmax = np.max(fi_nmax)
        fi_states = self.modelfns.fi_states()
        Nf = len(fi_states)

        # Gamma_d(e_in)
        gam_in = self.modelfns.gamma(0, e_in)
       
        # calculate partial cross sections 
        cs = np.zeros(Nf, dtype=float)
        for jfi in range(Nf):
            partial_cs = 0.0
            for i in range(fi_nmax[jfi]):
                F = self.modelfns.F(0, e_in)
                de = 0
                efactor = 1.0 / (total_energy - d_energies[i] - de)
                partial_cs += efactor * fi_overlaps[jfi,i] * in_overlaps[0,i] * (1 + efactor * F)

            e_fi = total_energy - self.modelfns.E0(fi_states[jfi])
            gam_fi = self.modelfns.gamma(0, e_fi)
            cs[jfi] = 0.5 * np.pi / e_in * gam_fi * gam_in * np.abs(partial_cs)**2
        
        return fi_states, cs

    def _calc_overlaps(self):
        '''
        Calculate overlaps of neutral and discrete-state vibrational states.
        '''

        eps = 1e-6
        nb = self.Nb[0]
        fi_states = self.modelfns.fi_states()
        Nf = len(fi_states)
        fi_overlaps = np.zeros((Nf, nb), dtype=float)
        fi_nmax = np.full(Nf, nb, dtype=int)
        print('Calculating overlaps fo final states...')
        for jfi in range(Nf):
            for i in range(nb):
                fi_overlaps[jfi,i] = self._psi_overlap_1d1D(fi_states[jfi], i)
                print('<nf={}|nd={}> = {:10.4e}'.format(jfi, i, fi_overlaps[jfi,i]))
                if np.abs(fi_overlaps[jfi,i]) < eps:
                    fi_nmax[jfi] = i
                    break
        
        in_overlaps = np.zeros(nb, dtype=float)
        in_states = self.modelfns.in_states()
        Ni = len(in_states)
        in_overlaps = np.zeros((Ni,nb), dtype=float)
        nmax = np.max(fi_nmax)
        print('Calculating overlaps for initial states...')
        for jin in range(Ni):
            for i in range(nmax):
                in_overlaps[jin,i] = self._psi_overlap_1d1D(in_states[jin], i)
                print('<ni={}|nd={}> = {:10.4e}'.format(jin, i, in_overlaps[jin,i]))

        d_energies = np.zeros(nmax, dtype=float)
        for i in range(nmax):
            d_energies[i] = self.modelfns.Ed(0, i)

        self.fi_overlaps = fi_overlaps
        self.in_overlaps = in_overlaps
        self.fi_nmax = fi_nmax
        self.d_energies = d_energies
        self._are_overlaps_calc = True


    def _basis_index(self, ns):

        ind = 0
        for i in reversed(range(self.NQ)):
            size = 1
            for j in range(i+1, self.NQ):
                size *= self.Nb[j]

            ind += ns[i] * size

        return ind


    def _gen_bs(self, ns):

        bs = np.zeros((self.N * self.Nd, self.Nd), dtype=float)

        for jd in range(self.Nd):
            ind = self._basis_index(ns) + jd * self.N
            bs[ind,jd] = 1.0 

        return bs


    def _gen_state_inds(self, states):

        inds = []
        for ns in states:
            inds.append(self._basis_index(ns))

        return inds


    def _init_solve(self, method):

        if method == 'scipy_sparse':
            self.solve = solve_scipy_sparse
        else:
            raise ValueError('Model: unknown solve method...')


    def _psi_overlap_1d1D(self, n0, nd):
        '''
        Return overlap of wave function of V0 and Vd <n0|nd>.
        '''
        eps = 1e-7 

        f = lambda x: self.modelfns.psi0(n0, x) * self.modelfns.psid(0, nd, x)
        integ =  scipy.integrate.quad(f, np.NINF, np.inf)
        if integ[1] > eps:
            print('Model._psi_overlap_1d1D: error estimate of integration is {:10.5e}'.format(integ[1]))

        return integ[0]
# *****************************************************************************

def solve_scipy_sparse(A, b):

    return scipy.sparse.linalg.spsolve(A.tocsc(), b)


       
