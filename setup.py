from setuptools import setup, find_packages
import os
# read the contents of your README file
#this_directory = os.path.abspath(os.path.dirname(__file__))
#with open(os.path.join(this_directory, 'README.md'), encoding='utf-8') as f:
#        long_description = f.read()

setup(
        name='mECD',
        version='0.1.1',
        description='ECD model of VE',
        author='Jan Dvorak',
        author_email='109869866+jdvorakml@users.noreply.github.com',
        packages=find_packages()
        )
