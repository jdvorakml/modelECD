import numpy as np
import scipy.sparse.linalg
import mECD.modelfns as modelfns
import mECD.hamiltonian as hamiltonian

# =============================================================================
class Model():

    def __init__(self, parameters):

        self.modelfns = modelfns.ModelFns(parameters)
        print(self.modelfns)

        self.Nd = self.modelfns.Nd
        self.NQ = self.modelfns.NQ
        self.Nb = np.array(parameters.Nb)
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


    def VEcs(self, el_energy, Nin):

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

    
    def _basis_index(self, ns):

        ind = 0
        for i in reversed(range(self.NQ)):
            size = 1
            for j in range(i+1, self.NQ):
                size *= self.Nb[j]

            ind += ns[i] * size

        return ind


    def _psi0(self, q, n):

        pass


    def _psid(self, q, n, a):

        pass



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
# *****************************************************************************

def solve_scipy_sparse(A, b):

    return scipy.sparse.linalg.spsolve(A.tocsc(), b)


       
