#!/usr/bin/python3
'''
Module for handling config files.
Currently, Config() can handle one or more values separated with commas with
optional use of physical units (eV, angstrom). The values are then converted into
atomic units. A file with constants has to be included.

Example of usage:
    Generating default parameters and constants: THESE FUNCTIONS ARE NOT UPDATED

        gen_default_config_model('example_model.ini')
        gen_default_config_calc('example_calc.ini')
        gen_constants('example_const.ini')

    Creating instances: 
        constants = Config('example_const.ini')
        model_param = Config('example_model.ini', 'example_const.ini')
        calc_param = Config('example_calc.ini', 'example_const.ini')

        print(constants)
        print(model_param)
        print(calc_param)

'''

import configparser
import ast
import os


# =============================================================================
def gen_default_config_model(configfile):
    ''' 
    Generates default settings of parameters and saves them into the file
    called "configfile".

    Parameters:
        configfile - name of the generated file with default settings

    '''

    config = configparser.ConfigParser()
    config.optionxform = str
    config['potentials'] = {}
    config['potentials']['omega_g'] = '1.0, eV'
    config['potentials']['omega_u'] = '1.0, eV'
    config['potentials']['E1'] = '1.0, eV'
    config['potentials']['kappa1'] = '1.0, eV'
    config['potentials']['E2'] = '1.0, eV'
    config['potentials']['kappa2'] = '1.0, eV'
    config['gamma'] = {}
    config['gamma']['a1'] = '1.0, eV'
    config['gamma']['L1'] = '-0.5'
    config['gamma']['b1'] = '1.0, eV'
    config['gamma']['a2'] = '1.0, eV'
    config['gamma']['L2'] = '-0.5'
    config['gamma']['b2'] = '1.0, eV'
    config['coupling'] = {}
    config['coupling']['lambda'] = '1.0, eV'

    
    with open(configfile, 'w') as filename:
        config.write(filename)

    print('gen_default_config_model: Default config file "{}" was created.'.format(configfile))

# *****************************************************************************

# =============================================================================
def gen_default_config_calc(configfile):
    ''' 
    Generates default settings of parameters and saves them into the file
    called "configfile".

    Parameters:
        configfile - name of the generated file with default settings

    '''

    config = configparser.ConfigParser()
    config.optionxform = str
    
    config['bases'] = {}
    config['bases']['n_g_max'] = str(10)
    config['bases']['n_u_max'] = str(10)
    config['vibrational_states'] = {}
    config['vibrational_states']['n_g_in'] = str(0)
    config['vibrational_states']['n_u_in'] = str(0)
    config['vibrational_states']['n_g_fi'] = str(0)
    config['vibrational_states']['n_u_fi'] = str(1)
    
    with open(configfile, 'w') as filename:
        config.write(filename)

    print('gen_default_config: Default config file "{}" was created.'.format(configfile))

# *****************************************************************************


# =============================================================================
def gen_constants(constantfile):
    '''
    Generates physical and mathematical constants and saves them into the file
    called "constantfile".

    Parameters:
        constantfile - name of the generated file with constants
    '''

    config = configparser.ConfigParser()
    config.optionxform = str

    config['phys_constants'] = {}
    config['phys_constants']['phys_h0'] = str(27.21138602)
    config['phys_constants']['phys_a0'] = str(0.52917721067)
    config['math_constants'] = {}
    config['math_constants']['pi'] = str(3.141592653589732)
    
    with open(constantfile, 'w') as filename:
        config.write(filename)

    print('gen_constants: Constant file "{}" was created.'.format(constantfile))

# *****************************************************************************

# =============================================================================
class Config():
    '''
    Object for setting parameters from the file called "configfile" with optional unit
    conversion from file "constantfile".
    The parameters are accessible as attributes of the object.

    Parameters:
        configfile - name of the config file

        Optional:
            constantfile - name of the file with pyhsical and mathematical 
                constants
    '''

    def __init__(self, configfile, constantfile=None):
        self.config = configparser.ConfigParser()
        # turn on case-sensitive
        self.config.optionxform = str

        if os.path.exists(configfile):
            self.config.read(configfile)
        else:
            print('Config: Configfile {} does not exist!'.format(configfile))
            raise SystemExit('=> Calculation is aborted !!!')
            

        self.configname = configfile

        # no file with constants is given
        if constantfile == None:
       
            self.set_attributes('config')

        # file with constants is given
        else:
            self.const = configparser.ConfigParser()
            self.const.optionxform = str
            self.constname = constantfile

            if os.path.exists(configfile):
                self.const.read(constantfile)
            else:
                print('Config: Configfile {} does not exist!'.format(constantfile))
                raise SystemExit('=> Calculation is aborted !!!')

            # set units as attributes 
            self.set_attributes('const')
            units = {
                    'eV': self.phys_h0,
                    'eV-1': 1.0 / self.phys_h0,
                    'angstrom': self.phys_a0,
                    'ang': self.phys_a0,
                    'angstroem': self.phys_a0,
                    'au': 1.0,
                    'a.u.': 1.0,
                    }
            self.set_attributes_units('config', units)
              

    def set_attributes(self, name):
        '''
        set attributes without unit conversion.
        '''
        sections = getattr(self, name).sections()
        for section in sections:
            for key in getattr(self, name)[section]:
                string = getattr(self,name)[section].get(key)
                # remove all white spaces and then split in commas
                val = ''.join(string.split()).split(',')

                values = []                
                for s in val:
                    values.append(string_to_value(s))

                if len(values) == 1:
                    setattr(self, key, values[0])
                else:
                    setattr(self, key, values)


    def set_attributes_units(self, name, units):
        '''
        Set atributes with unit conversion.
        '''
        sections = getattr(self, name).sections()
        for section in sections:
            for key in getattr(self, name)[section]:
    
                string = getattr(self, name)[section].get(key)
                # remove all white spaces and then split in commas
                val = ''.join(string.split()).split(',')
                values = []   
                for s in val:
                    values.append(string_to_value(s))

                if len(values) > 1:
                    
                    if isinstance(values[-1], str):
                        for unit in units:
                            if values[-1] == unit:
                                for i in range(len(values)-1):
                                    values[i] = values[i] / units[unit]
                                break
                        if len(values) == 2:
                            val = values[0]
                        else:
                            val = values[0:-1]

                    else:
                        val = values[:]
                else:
                   val = values[0]
   
                setattr(self, key, val)


    def print_attributes(self, name):
        sections = getattr(self, name).sections()
        for section in sections:
            for key in getattr(self, name)[section]:
                print(key, ' = ', getattr(self, key))


    def __str__(self):
        print('*' * 80)
        print('Configuration saved in file "{}":'.format(self.configname))
        if getattr(self, 'const', False):
            print('Relevant parameters are showed in a.u.'.format(self.configname))
        print('*' * 80)

        self.print_attributes('config')
        if getattr(self, 'const', False):
            print('-' * 80)
            print('Constants saved in file "{}":'.format(self.constname))
            print('-' * 80)
            self.print_attributes('const')
       
        return '-' * 80
# *****************************************************************************


def string_to_value(string):
    '''
    Evaluate string to bool, None, int, float or string.
    '''
    for value in (True, False, None):
        if str(value) == string:
            return value
    else:
        try:
            return int(string)
        except ValueError:
            try:
                return float(string)
            except ValueError:
                return string


#gen_default_config_model('example_model.ini')
#gen_default_config_calc('example_calc.ini')
#gen_constants('example_const.ini')

#constants = Config('constants.ini')
#model = Config('parameters_model.ini', 'constants.ini')
#calc = Config('parameters_calc.ini')
#print(calc)
#calc = Config('parameters_calc.ini', 'constants.ini')
#print(constants)
#print(model)
#print(calc)
