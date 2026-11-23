"""Code for all input parameters which need to be defined

@author: Zarah Aigner
"""
import numpy as np

# constants
AMU_TO_ME = 1822.888486 #atomic units
m_He = 4.002602 #atomic units, https://physics.nist.gov/cgi-bin/Compositions/stand_alone.pl?ele=he
m_Li = 6.941 #atomic units, https://physics.nist.gov/PhysRefData/Handbook/Tables/lithiumtable1.htm

mu = (m_He * m_Li) / (m_He + m_Li) * AMU_TO_ME

# Grid and Curves
n_states = 4 #number of PECs
N = 1000 #number of gridpoints

R = np.linspace(1.5, 5.5, N) #spatial grid
dR = R[1] - R[0] #grid spacing

