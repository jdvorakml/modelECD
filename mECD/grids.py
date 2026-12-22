import numpy as np
import math
        
def lin(xmin, xmax, num):

    return np.linspace(xmin, xmax, num, dtype=float)

def log(xmin, xmax, num):

    ymin = math.log10(xmin)
    #ymax = ymin + math.log(xmax)
    ymax = math.log10(xmax)
    i = np.arange(num)
    pp = (ymax - ymin) / (num - 1)
    exponent = i * pp + ymin
    return 10**exponent
    

def var(xmin, xmax, num, alpha_den):

    pp1 = (xmax - xmin) / (math.exp(alpha_den) - 1)
    pp2 = alpha_den / (num -1)
    i = np.arange(num)
    
    return xmin + pp1 * (np.exp(pp2 * i) - 1.0)
        
