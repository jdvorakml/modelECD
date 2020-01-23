from distutils.core import setup, Extension
import os

module = Extension(name='libdelta', sources=['delta.c'])

setup(name='libdelta', 
      description='Calculate delta integral',
      ext_modules=[module])
