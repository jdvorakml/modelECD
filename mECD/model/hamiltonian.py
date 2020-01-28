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

        self.__str__()
   
        self.H = self.get_no_e_H()

        self.plot_matrix(self.H)


    def __str__(self):

        print('-' * 80)
        print('Hamiltonian: Parameters of the Hamiltonian in the basis:')
        print('-' * 80)

        print('Nd = ', self.Nd)
        print('NQ = ', self.NQ)
        for i in range(len(self.Nb)):
            print('N' + str(i+1) + ' = ', self.Nb[i])
        
        print('N = ', self.N)
        print('N * Nd = ', self.N * self.Nd)
        print('*' * 80)


    def basis_index(self, ns):

        ind = 0
        for i in reversed(range(self.NQ)):
            size = 1
            for j in range(i+1, self.NQ):
                size *= self.Nb[j]

            ind += ns[i] * size

        return ind


    def get_A(self, energy):
        '''
        Return A = E - Heff(E) for energy E.
        '''

        A = self.H.copy()
        full_diag = A.diagonal() + self.get_e_diagonal(energy)
        A.setdiag(full_diag)

        return A


    def get_no_e_H(self):
        '''
        Return energy independent part of E - Heff as a scipy sparse diags matrix.
        '''
        
        # main diagonal
        diag = self.get_no_e_diagonal()
       
        # offdiagonals from V
        offsets, offdiags = self.get_main_offdiags()
        # offdiagonal from U
        offset2, offdiags2 = self.get_offdiags()
        
        # if there is a diagonal in offdiags2 which begins in the same
        # position as a diagonal from offdiags then sum these diagonals
        for i in range(len(offset2)):
            if offset2[i] in offsets:
                ind = offsets.index(offset2[i])
                offdiags[ind] += offdiags2[i]
            else:
                offsets.append(offset2[i])
                offdiags.append(offdiags2[i])

        # sort positions and diagonals
        if len(offsets) > 0:
            offsets, offdiags = zip(*sorted(zip(offsets, offdiags)))
          
        # in offdiags only diagonals in upper triangular matrix
        # add symmetrically these diagonals to lower triangular matrix
        diagonals = []
        off = []
        for i in reversed(range(len(offsets))):
            off.append(-offsets[i])
            diagonals.append(offdiags[i])

        off.append(0)
        diagonals.append(diag)
        for i in range(len(offsets)):
            off.append(offsets[i])
            diagonals.append(offdiags[i])

        #for i in range(len(off)):
        #    print('offset = ', off[i], 'len = ', len(diagonals[i]))
        
        return scipy.sparse.diags(diagonals, off)


    def plot_matrix(self, matrix):
        '''
        Plot structure of a matrix.
        '''

        import matplotlib.pyplot as plt
        matrix = matrix.toarray()
       
        title = 'number of discrete states Nd = ' + str(self.Nd) 
        title += ', number of vib modes NQ = ' + str(self.NQ) + '\n'
        title += 'basis sizes in Q modes: '
        for ni in range(self.NQ):
            title += 'N' + str(ni+1) + ' = ' + str(self.Nb[ni]) + ', '
        title = title[0:-2]
        title += '\ntotal basis size N = ' + str(self.N) + '\n'
        title += 'total size Nd * N = ' + str(self.Nd * self.N)

        plt.title(title)
        plt.spy(matrix, markersize=2)
        for i in range(1, self.Nd):
            plt.hlines(i * self.N - 0.5, 0, self.Nd * self.N, alpha=1.0)
            plt.vlines(i * self.N - 0.5, 0, self.Nd * self.N, alpha=1.0)
 
        size = self.N
        alpha = 0.4
        for ni in range(self.NQ-1):
            size /= self.Nb[ni]
            x = size
            while x < self.N * self.Nd:
                plt.hlines(x - 0.5, 0, self.Nd * self.N, alpha=alpha)
                plt.vlines(x - 0.5, 0, self.Nd * self.N, alpha=alpha)
                x += size
            
            alpha /= 2

        plt.show()

    
    def get_no_e_diagonal(self):
        '''
        Return energy-independent terms of diagonal of -Heff.
        '''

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
   
            diag = np.full(self.N, -self.model.ed[d], dtype=float)

            diag -= E0 + dEd

            diagonal[istart:iend] = diag
            istart += self.N
            iend += self.N
        
        return diagonal


    def get_e_diagonal(self, energy):
        '''
        Return energy-dependent terms of diagonal of A = E - Heff.
        '''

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
        '''
        Return offdiagonals of E - Heff, which have origin in discrete states (linear and quadratic dependence
        of Vds on Qs - matrix -V), and positions where these offdiagonals begin. 

        '''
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

        # create offdiagonals - linear terms in Qs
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
                coef = -self.model.cd[d,ni] / np.sqrt(2.0)

                if coef != 0.0:
                    pv[dstart:dend] = coef * ppv2

                dstart += N
                dend += N
            
            if np.any(pv != 0.0):
                beginnings_lin.append(nrep) 
                size = Nd * N - nrep
                offdiags_lin.append(pv[0:size])

        # create offdiagonals - quadratic terms in Qs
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
                coef = -0.25 * (self.model.omegad[d,ni] - self.model.omega0[ni]) / np.sqrt(2.0)

                if coef != 0.0:
                    pv[dstart:dend] = coef * ppv2

                dstart += N
                dend += N

            if np.any(pv != 0.0):
                beginnings_quad.append(2 * nrep) 
                size = Nd * N - 2 * nrep
                offdiags_quad.append(pv[0:size])

        return beginnings_lin[::-1] + beginnings_quad[::-1], offdiags_lin[::-1] + offdiags_quad[::-1]


    def get_offdiags(self):
        '''
        Return offdiagonals of E - Heff, which have origin in vibronic coupling (matrix -U),
        and the positions where these offdiagonals begin.
        '''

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
                #print('ni = ', ni, 'nblock = ', nblocks)
                pv = np.zeros(nblocks * N, dtype=float)
        
                dstart = 0
                dend = N
                for i in range(nblocks):
                    coef = -self.model.lambdad[i,dcol+i,ni] / np.sqrt(2.0)

                    if coef != 0.0:
                        pv[dstart:dend] = coef * ppv2

                    dstart += N
                    dend += N
            
                if np.any(pv != 0.0):
                    size = nblocks * N - nrep
                    beginnings.append(dcol * N + nrep) 
                    #print('ni = ', ni, 'size = ', size, 'len(pv) = ', len(pv))
                    offdiags.append(pv[0:size])
                    beginnings.append(dcol * N - nrep)
                    zeros = np.zeros(nrep, dtype=float)
                    offdiags.append(np.concatenate((zeros, pv[0:size], zeros)))


        #for i in range(len(beginnings)):
        #    print('beg = ', beginnings[i], 'len = ', len(offdiags[i]))
        #print(len(beginnings))
        #print(len(offdiags))
      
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


     
