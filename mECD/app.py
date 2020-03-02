#!/usr/bin/env python3
import sys
import os
directory = '/home/jdvorak/projects/python_scripts'
if os.path.exists(directory):
    sys.path.append(directory)
directory = '/home/jdvor/projects/python_scripts'
if os.path.exists(directory):
    sys.path.append(directory)

import argparse
import shutil
import timeit
import numpy as np
import gen_config as cf
import fdtools
import grids as grids
import mECD.model as model

class App:

    def __init__(self):
        
        # parse command line arguments
        parser = argparse.ArgumentParser(prog='mECD', description='Calculate VE cross sections in ECD model.')
        default_config = 'config.ini'
        parser.add_argument('-f', '--fconfig', type=str,
                default=default_config, 
                help='configuration file (default: ' + default_config + ')')

        parser.add_argument('-s', '--simple', action='store_true',
                help='simple run - only cross_sections dir is created in runtime dir')

        args = parser.parse_args()
        self.configfile = args.fconfig
        self.simple_run = args.simple

        self.parameters = cf.Config(self.configfile)


    def _dir_init(self):
       
        if self.simple_run:
            # simple run - only cross_sections dir is created in runtime dir
            self.dirname = ''
        else:
            # create output dir if it does not exist
            output = self.parameters.output_dir
            fdtools.create_dir_if_not_exist(output)

            # create dirname dir in output dir
            # override = True - no new dirname is created
            # override = False - nwe dir is created with name dirname_1, if this dir
            # also exists then dirname_2 etc.
            dirname = os.path.join(output, self.parameters.dirname)
            if self.parameters.override:
                self.dirname = fdtools.create_dir_if_not_exist(dirname)
            else:
                self.dirname = fdtools.create_new_dir(dirname)
        
        # create dirs in self.dirname
        #configdir = os.path.join(dirname, 'config')
        #fdtools.create_dir_if_not_exist(configdir)
        configdir = self.dirname
        cs_dir = os.path.join(self.dirname, 'cross_sections')
        self.cs_dir = fdtools.create_dir_if_not_exist(cs_dir)
        
        if not self.simple_run:
            # copy config file to configdir
            print('Copying configfile "{}" to "{}"...'.format(self.configfile, configdir))
            shutil.copy2(self.configfile, configdir)

    def run(self):

        start = timeit.default_timer()
        print('=' * 80)
        print('Calculating VE cross sections in ECD model')
        print('=' * 80)

        self._dir_init()
        self.calc('full')
        if self.parameters.calc_mBorn1:
            self.calc('mBorn1')
        #self.calc('mBorn2')
        
        time = timeit.default_timer() - start
        print('*' * 80)
        print('Calculation done in {:.4f} seconds.'.format(time))
        print('*' * 80)


    def calc(self, method):

        if method not in ['full', 'mBorn1', 'mBorn2']:
            raise ValueError('app.calc: uknown method...')

        mECD = model.Model(self.parameters)
        NQ = mECD.NQ 

        el_energies = self.gen_energy_grid()
        Ne = len(el_energies)
        in_states = mECD.modelfns.in_states()
        Ni = len(in_states)
        nin_i = 1
        for nin in in_states:
            print('-' * 80)
            if method == 'full':
                print('Calculating VE ' + vib_state_str(nin) + '-> all final states...')
            elif method == 'mBorn1':
                print('Calculating mBorn1 approximation of VE ' + vib_state_str(nin) + '-> all final states...')

            print('-' * 80)
            fi_states = mECD.modelfns.fi_states()
            
            # create files for cross sections
            filename = in_vib_filename(nin, method)
            filename = os.path.join(self.cs_dir, filename)
            f = open(filename, 'wb')

            header = 'cross section of vibrational excitation in ECD model'
            if method == 'full':
                header += ' - nonlocal calculation\n'
            elif method == 'mBorn1':
                header += ' - modified Born approximation 1'
            elif method == 'mBorn2':
                header += ' - modified Born approximation 2'


            header += 'name of the model = ' + mECD.modelfns.modelname + '\n'
            header += 'initial vibrational state of molecule in = ' + vib_state_str(nin)
            header += ' (excitations in Q vib modes)\n'
            header += 'columns:\n'
            header += 'col1 = electron energy (eV)'
            i = 1
            for nfi in fi_states:
                i += 1
                header += '\ncol' + str(i) + ' = VEcs in -> fi ' + vib_state_str(nfi) + ' (dimensionless)'
            np.savetxt(f, [], header=header)
            
            # format for printing
            fmt = '%.6e'
            for i in range(len(fi_states)):
                fmt += '  %.8e'

            en = 1
            for ele in el_energies:
                if method == 'full': 
                    fis, cs = mECD.VEcs(ele, nin)
                elif method == 'mBorn1':
                    fis, cs = mECD.VEcs_mBorn1(ele, nin)
                elif method == 'mBorn2':
                    fis, cs = mECD.VEcs_mBorn2(ele, nin)

                data = np.column_stack([ele*self.parameters.phys_h0, *cs])
                print('[I{0:}/{1:} E{2:}/{3:}] e, cs =  {4:.4f} eV {5:.6f}'.format(nin_i, Ni, en, Ne,
                    ele * self.parameters.phys_h0, cs[0]))
                np.savetxt(f, data, fmt=fmt)

                en += 1

            print('Saving cross sections to "{}"...'.format(filename))
            f.close()

            nin_i += 1
        
    
    def gen_energy_grid(self):
        '''
        Generate energy grid - linear, logarithmic or variable
        '''
        grid_type = self.parameters.grid_type
        emin = self.parameters.emin
        emax = self.parameters.emax
        enum = self.parameters.enum
        var_dens = self.parameters.var_dens

        if grid_type == 'lin':
            return grids.lin(emin, emax, enum)
        elif grid_type == 'log':
            return grids.log(emin, emax, enum)
        elif grid_type == 'var':
            return grids.var(emin, emax, enum, var_dens)
        else:
            raise ValueError('Unknown value of "{}".'.format(grid_type))


def vib_state_str(ns):

    s = '('
    for ni in ns:
        s += str(ni) + ','

    return s[0:-1] + ')'


def in_vib_filename(nin, method):
    
    filename = 'VEin'
    for ni in nin:
        filename += str(ni) + '_'
        
    filename = filename[0:-1]
    if method == 'full':
        return filename + '.dt'
    else:
        return filename + '_' + method + '.dt'

    

if __name__ == '__main__':
    App().run()
