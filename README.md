# QuantumDynamics

### Schrödinger Equation for Wavepacket Propagation
$i \hbar \frac{\partial \psi}{\partial t} = [-\frac{1}{2 \mu} \frac{\partial^2}{\partial R^2} + V(R) - i W_\mathrm{CAP}]\psi$


### Potential Energy Curves (PECs):
The wavepacket will be propagated on one or more PECs, whereas therefore either example curves (as in code file main.py or main_without_CAP.py) can be used, or artificially produced ones (example therefore given in file main_cc.py).

### Description:
The quantum dynamics was implemented for the time dependent Schrödinger equation, whereas in one version the Complex Absorption Potential was added to the Hamiltonian and in the other version the Hamiltonian was used without the CAP. For a more precise description, see the document "Description_Quantumdynamics.pdf".  

### Sources:
- Sarkar, P., Chattopadhyay, R., & Bhattacharjee, J. K. (2024). Quantum dynamics of wave packets in a Morse potential: A dynamical system approach. Phys. Rev. E, 110(3), 034207. https://doi.org/10.1103/PhysRevE.110.034207   

- Vibók, Á., & Halász, G. J. (2001). Parametrization of complex absorbing potentials for time-dependent quantum dynamics using multi-step potentials. Phys. Chem. Chem. Phys., 3(15), 3048–3051. https://doi.org/10.1039/b101900g   

- Finlay, R., Fung, T., & Seneta, E. (2011). Autocorrelation Functions. Int. Stat. Rev., 79(2), 255–271. https://doi.org/10.1111/j.1751-5823.2011.00148.x   

- Crank, J., & Nicolson, P. (1996). A practical method for numerical evaluation of solutions of partial differential equations of the heat-conduction type. Adv. Comp. Math., 6(1), 207–226. (Nachdruck aus: Proceedings of the Cambridge Philosophical Society, 43(1), 50–67, 1947).
