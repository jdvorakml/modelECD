'''Construct E-H_eff matrix '''

import numpy as np
import scipy.sparse
import scipy.linalg


class Hamiltonian:

    def __init__(self, model, parameters):

        self.model = model
        
        self.Nd = self.model.Nd
        self.NQ = self.model.NQ
        self.Nb = np.array(parameters.Nb)
        self.N = np.prod(self.Nb)

        self.get_H()


    def basis_index(self, ns):

        ind = 0
        for i in reversed(range(self.NQ)):
            size = 1
            for j in range(i+1, self.NQ):
                size *= self.Nb[j]

            ind += ns[i] * size

        return ind


    def get_H(self):


        diag = self.get_no_e_diagonal()
        
        offset1, offdiags1, offset2, offdiags2 = self.get_main_offdiags()
        offset3, offdiags3 = self.get_offdiags()

        offsets = offset1 + offset2 + offset3
        offdiags = offdiags1 + offdiags2 + offdiags3

        print(offsets)

        

    
    def get_no_e_diagonal(self):

        ns = self.generate_ns_table()
        diagonal = np.zeros(self.N * self.Nd, dtype=float)
 
        istart = 0
        iend = self.N
      
        for d in range(self.Nd):

            E0 = np.full(self.N, 0.0, dtype=float)
            dEd = np.full(self.N, 0.0, dtype=float)
            for ni in range(self.NQ):
                E0 += self.model.omega0[ni] * ns[ni]
                dEd += 0.5 * (self.model.omegad[d,ni] - self.model.omega0[ni]) * ns[ni]
   
            diag = np.full(self.N, self.model.ed[d], dtype=float)

            diag += E0 + dEd

            diagonal[istart:iend] = diag
            istart += self.N
            iend += self.N
        
        return diagonal


    def get_e_diagonal(self, energy):

        ns = self.generate_ns_table()
        diagonal = np.full(self.N * self.Nd, energy, dtype=complex)
 
        istart = 0
        iend = self.N
      
        for d in range(self.Nd):

            E0 = np.full(self.N, 0.0, dtype=float)
            for ni in range(self.NQ):
                E0 += self.model.omega0[ni] * ns[ni]
   
            energies = np.full(self.N, energy, dtype=float)
            energies -= E0
            vectF = np.vectorize(self.model.F)
            diagonal[istart:iend] -= vectF(d, energies)
            istart += self.N
            iend += self.N
       
        return diagonal


    def get_main_offdiags(self):

        NQ = self.NQ
        Nd = self.Nd
        N = self.N
        Nb = self.Nb

        offdiags_lin = []
        offdiags_quad = []

        beginnings_lin = []
        beginnings_quad = []

        nrep = N
        ntile = 1

        # create off diagonals - linear terms in Qs
        for ni in range(NQ):
            pv = np.zeros(Nd * N, dtype=float)
            Ni = Nb[ni]
            nrep //= Ni

            ppv1 = np.concatenate((np.repeat(np.sqrt(np.arange(1, Ni)), nrep), np.zeros(nrep)))
            ppv2 = np.tile(ppv1, ntile)

            ntile *= Ni

            dstart = 0
            dend = N
            for d in range(Nd):
                coef = self.model.cd[d,ni] / np.sqrt(2.0)

                if coef != 0.0:
                    pv[dstart:dend] = coef * ppv2

                dstart += N
                dend += N
            
            if np.any(pv != 0.0):
                beginnings_lin.append(nrep) 
                size = Nd * N - nrep
                offdiags_lin.append(pv[0:size])

        # create off diagonals - quadratic terms in Qs
        nrep = N
        ntile = 1
        for ni in range(NQ):
            pv = np.zeros(Nd * N, dtype=float)
            Ni = Nb[ni]
            nrep //= Ni

            ppv0 = np.sqrt(np.arange(2, Ni) * np.arange(1, Ni-1))
            ppv1 = np.concatenate((np.repeat(ppv0, nrep), np.zeros(2*nrep)))
            ppv2 = np.tile(ppv1, ntile)

            ntile *= Ni

            dstart = 0
            dend = N
            for d in range(Nd):
                coef = 0.25 * (self.model.omegad[d,ni] - self.model.omega0[ni]) / np.sqrt(2.0)

                if coef != 0.0:
                    pv[dstart:dend] = coef * ppv2

                dstart += N
                dend += N

            if np.any(pv != 0.0):
                beginnings_quad.append(2 * nrep) 
                size = Nd * N - 2 * nrep
                offdiags_quad.append(pv[0:size])

        return beginnings_lin[::-1], offdiags_lin[::-1], beginnings_quad[::-1], offdiags_quad[::-1]


    def get_offdiags(self):

        NQ = self.NQ
        Nd = self.Nd
        N = self.N
        Nb = self.Nb

        offdiags = []
        beginnings = []

        nrep = N
        ntile = 1
        for ni in range(NQ):
            Ni = Nb[ni]
            nrep //= Ni

            ppv1 = np.concatenate((np.repeat(np.sqrt(np.arange(1, Ni)), nrep), np.zeros(nrep)))
            ppv2 = np.tile(ppv1, ntile)

            ntile *= Ni

            for dcol in range(1, Nd):
                nblocks = Nd - dcol
                pv = np.zeros(nblocks * N, dtype=float)
        
                dstart = 0
                dend = N
                for i in range(Nd - dcol):
                    coef = self.model.lambdad[i,dcol+i,ni] / np.sqrt(2.0)

                    if coef != 0.0:
                        pv[dstart:dend] = coef * ppv2

                    dstart += N
                    dend += N
            
                if np.any(pv != 0.0):
                    beginnings.append(nblocks * N + nrep) 
                    size = Nd * N - nblocks - nrep
                    offdiags.append(pv[0:size])

      
        return beginnings[::-1], offdiags[::-1]


    def generate_ns_table(self):

        ns = np.full((self.NQ, self.N), 0.0, dtype=float)

        nrep = self.N
        ntile = 1
        for ni in range(self.NQ):

            nimax = self.Nb[ni]
            nrep /= nimax
            ns[ni] = np.tile(np.repeat(np.arange(nimax), nrep), ntile) + 0.5
            ntile *= nimax

        return ns


     
