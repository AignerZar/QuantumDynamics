"""Code for Quantum dynamics, wavepacket propagation

@author: Zarah Aigner

Sources: https://journals.aps.org/pre/pdf/10.1103/PhysRevE.110.034207
"""
from pathlib import Path
import numpy as np
import argparse
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from scipy.integrate import trapezoid
from scipy.sparse import diags, identity, bmat
from scipy.sparse.linalg import splu
from scipy.optimize import brentq #https://docs-scipy-org.translate.goog/doc/scipy/reference/generated/scipy.optimize.brentq.html?_x_tr_sl=en&_x_tr_tl=de&_x_tr_hl=de&_x_tr_pto=sc
from scipy.integrate import cumulative_trapezoid
from matplotlib.animation import FuncAnimation, PillowWriter # animation libraries

N = 4000 #number of gridpoints

R = np.linspace(0, 25, N) #spatial grid
dR = R[1] - R[0] #grid spacing

# constants
amu_to_me = 1822.888486 #atomic units
m_he = 4.002602 #atomic units, https://physics.nist.gov/cgi-bin/Compositions/stand_alone.pl?ele=he
m_li = 6.941 #atomic units, https://physics.nist.gov/PhysRefData/Handbook/Tables/lithiumtable1.htm

mu = (m_he * m_li) / (m_he + m_li) * amu_to_me

fs_to_au = 41.3413745758
dT_fs = 0.2 # fs 
T_final_fs = 5000.0 # fs


"""
Definition of two PECs which sould later couple together -> morse potential energy curves, function definition see https://de.wikipedia.org/wiki/Morse-Potential
"""
def morse(R, D, a, Re, E):
    return D * (1 - np.exp(-a * (R-Re)))**2 + E

# first curve
D1_morse = 0.006
a1 = 0.5
Re1 = 5.0
E1 = 0.0

# second curve
D2_morse = 0.004 #attention D2 is already defined below
a2 = 0.45
Re2 = 8.0
E2 = 0.0015

V1 = morse(R, D1_morse, a1, Re1, E1)
V2 = morse(R, D2_morse, a2, Re2, E2)

"""
Coupling Function -> Gaussian Function --------------------------------------------------------------------------------------------------------------
"""
Rc = brentq(lambda x: morse(x, D1_morse, a1, Re1, E1) - morse(x, D2_morse, a2, Re2, E2), Re1, Re2)
C0, sigma_c = 0.0005, 0.6
coupling = C0 * np.exp(-(R - Rc)**2 / (2 * sigma_c**2))

# adiabatic eigenvalues 
center = (V1 + V2) / 2
gap = np.sqrt(((V1 - V2) / 2)**2 + coupling**2)
V_minus, V_plus = center - gap, center + gap

"""
Initializing the Wave Packet
"""
R0, sigma, p0 = Re1 + 0.3, 0.5, 6.0
psi1 = np.exp(-(R-R0)**2 / (4*sigma**2) + 1j*p0*(R-R0))
psi1 /= np.sqrt(np.sum(np.abs(psi1)**2) * dR)
psi2 = np.zeros(N, dtype=complex)
psi = np.concatenate((psi1, psi2))

"""
CAP: Complex absorbing potential, https://doi.org/10.1039/b101900g , using quadratic potential-------------------------------------------------------
"""
R_cap = R[0] + 0.8*(R[-1]-R[0]) #initial definition -> vary for better feeling
#W = np.zeros_like(R)
eta = 0.005
#eta = 0.0 if args.no_cap else 0.005
W = eta * np.maximum(R - R_cap, 0.0)**2
W_mat = diags(W, format='csc')

"""
Hamilton Operator-------------------------------------------------------------------------------------------------------------------------------------
"""
D2 = diags([np.ones(N - 1), -2 * np.ones(N), np.ones(N - 1)], offsets=[-1, 0, 1], format="csc") / dR**2 #csc format for better computaation
T = (-1 / (2 * mu)) * D2 #kinetic partH1 = T + diags(V1, format='csc')
H1 = T + diags(V1, format='csc')    
H2 = T + diags(V2, format='csc')
C = diags(coupling, format='csc')
H = bmat([[H1, C], [C, H2]], format='csc')
H_cap = H - 1j * bmat([[W_mat, None], [None, W_mat]], format='csc')

"""
Time Propagation-------------------------------------------------------------------------------------------------------------------------------------
"""
# Time propagation -> Cranck nicolson 
n_steps = int(round(T_final_fs / dT_fs))
dT_au = dT_fs * fs_to_au
times_fs = np.arange(n_steps + 1) * dT_fs

I = identity(2*N, dtype=complex, format="csc")
A = (I + 0.5j * dT_au * H_cap).tocsc()
B = (I - 0.5j * dT_au * H_cap).tocsc()
solver = splu(A)

P1 = np.zeros(n_steps+1) #population on first curve
P2 = np.zeros(n_steps+1) #population on second curve
norm = np.zeros(n_steps+1)
frame_stride = max(1, n_steps // 120)
frames, frame_times = [], []
snapshots = {}
snapshot_steps = {0, n_steps//2, n_steps}

# Initializations for the energy computation values
E_tot = np.zeros(n_steps + 1)
E_kin = np.zeros(n_steps + 1)
E_pot1 = np.zeros(n_steps + 1)
E_pot2 = np.zeros(n_steps + 1)
E_C = np.zeros(n_steps + 1)
sigma_E = np.zeros(n_steps + 1)

for step in range(n_steps+1):
    psi1, psi2 = psi[:N], psi[N:]
    density1, density2 = np.abs(psi1)**2, np.abs(psi2)**2
    P1[step] = np.sum(density1)*dR
    P2[step] = np.sum(density2)*dR
    norm[step] = P1[step] + P2[step]
    if norm[step] > 1e-12:
        factor = dR / norm[step] #N in formula for energy, variable N already used
        # total energy -> for the computation of the energies I still use the hamiltonian without the CAP
        Hpsi = H @ psi 
        E_tot[step] = np.vdot(psi, Hpsi).real * factor
        #kinetic energy
        E_kin[step] = (np.vdot(psi1, T @ psi1) + np.vdot(psi2, T @ psi2)).real * factor
        #pptential energy
        E_pot1[step] = np.sum(V1 * density1) * factor
        E_pot2[step] = np.sum(V2 * density2) * factor
        E_C[step] = 2 * np.vdot(psi1, coupling * psi2).real * factor

        # uncertainty of energy
        residual = Hpsi - E_tot[step] * psi
        sigma_E[step] = np.sqrt(np.vdot(residual, residual).real * factor)

    if step in snapshot_steps:
        snapshots[step] = (density1.copy(), density2.copy())
    if step % frame_stride == 0 or step == n_steps:
        frames.append((density1.copy(), density2.copy()))
        frame_times.append(times_fs[step])
    if step < n_steps:
        psi = solver.solve(B @ psi)

"""
Plotting the results-----------------------------------------------------------------------------------------------------------------------------------------
"""  
fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(R, V1, color='lightblue', label='Curve 1')
ax.plot(R, V2, color='purple', label='Curve 2')
#ax.plot(R, V_minus, '--', color='gray', label='Adiabatic eigenvalues')
#ax.plot(R, V_plus, '--', color='gray')
ax.plot(R, coupling, ':', label=r"Coupling $W(R)$")
#ax.axvline(Rc, color='gray', ls=':', label='Diabatic crossing')
#ax.axvspan(R_cap, R[-1], color='violet', alpha=0.1, label='CAP region' if eta else 'CAP off')
ax.set(xlabel='R [bohr]', ylabel='Energy [Ha]', ylim=(-0.0005, 0.012))
ax.legend(ncol=2)
fig.tight_layout()
plt.savefig("CoupledCurves.pdf")

fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(times_fs, P1, label='State 1', color='blue')
ax.plot(times_fs, P2, label='State 2', color='lightgreen')
ax.plot(times_fs, norm, '--', label='Total norm')
ax.plot(times_fs, 1-norm, ':', label='Absorbed probability', color='pink')
ax.set(xlabel='Time [fs]', ylabel='Population', ylim=(-0.02, 1.02))
ax.legend()
fig.tight_layout()

colors = ['lightblue', 'lightgreen', 'purple']

fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)

for (step, densities), color in zip(snapshots.items(), colors):
    for ax, density in zip(axes, densities):
        ax.plot(R, density, color=color, 
                label=f't = {times_fs[step]:.1f} fs')

for i, ax in enumerate(axes, 1):
    ax.set_ylabel(fr'$|\psi_{i}|^2$ [1/bohr]')
    ax.legend()

axes[-1].set_xlabel('R [bohr]')
fig.tight_layout()


plt.show()



"""
Plotting the animation---------------------------------------------------------------------------------------------------------------------------------------------------
"""
# https://matplotlib.org/stable/api/_as_gen/matplotlib.animation.FuncAnimation.html 
fig, (ax_plot, ax_density) = plt.subplots(2, 1, figsize=(10,7), sharex=True)
ax_plot.plot(R, V1, color="lightblue", label=r"Diabatic state 1")
ax_plot.plot(R, V2, color="purple", label=r"Diabatic state 2")
ax_plot.plot(R, coupling, ':', color="lightgreen", label=r"Coupling")
# Moving points on the potential energy curves
point1, = ax_plot.plot([], [], "o", color="tab:blue", ms=8, label=r"$\langle R\rangle_1(t)$")
point2, = ax_plot.plot([], [], "o",color="tab:orange", ms=8, label=r"$\langle R\rangle_2(t)$")
ax_plot.axvline(Rc, color="gray", ls='--')
ax_plot.set(ylabel=r"Energy [Ha]", ylim=(-0.0005, 0.012))
ax_plot.legend()
line1, = ax_density.plot([], [], color='tab:blue', label=r'$|\psi_1|^2$')
line2, = ax_density.plot([], [], color='tab:orange', label=r'$|\psi_2|^2$')
max_density = max(float(max(d1.max(), d2.max())) for d1, d2 in frames)
ax_density.set(xlabel='R [bohr]', ylabel='Probability density [1/bohr]', xlim=(R[0], R[-1]), ylim=(0, 1.1*max_density))
ax_density.legend()
if eta:
    for ax in (ax_plot, ax_density):
        ax.axvspan(R_cap, R[-1], color='purple', alpha=0.1)
title = fig.suptitle('')
# function to call at each frame
def update(frame):
    d1, d2 = frames[frame]
    line1.set_data(R, d1)
    line2.set_data(R, d2)
    pop1, pop2 = np.sum(d1)*dR, np.sum(d2)*dR
    if pop1 > 1e-6:
        mean_R1 = np.sum(R * d1) * dR / pop1
        point1.set_data([mean_R1], [np.interp(mean_R1, R, V1)])
    else:
        point1.set_data([], [])
    # Mean position on potential curve 2
    if pop2 > 1e-6:
        mean_R2 = np.sum(R * d2) * dR / pop2
        point2.set_data([mean_R2], [np.interp(mean_R2, R, V2)])
    else:
        point2.set_data([], [])

    title.set_text(f't = {frame_times[frame]:.1f} fs | P1 = {pop1:.3f} | P2 = {pop2:.3f} | N = {pop1+pop2:.3f}')
    point1.set_markersize(12 * np.sqrt(pop1))
    point2.set_markersize(12 * np.sqrt(pop2))

    return line1, line2, title
ani = FuncAnimation(fig, update, frames=len(frames), interval=250, blit=False) # return value unused, interval is delay between the frames in ms
fig.tight_layout(rect=[0, 0, 1, 0.95])
output = Path(__file__).resolve().parent / 'coupled_morse.gif' #defining the path the gif should be stored 
ani.save(output, writer=PillowWriter(fps=10))
print(f'Animation saved: {output}')
plt.show()
# else:
#     plt.close('all')


"""
Plotting energy values -> those lines were written by ChatGPT (faster than typing in by myself)
"""
plt.figure(figsize=(10, 5))
plt.plot(times_fs, E_tot, color="black", lw=2, label="Total energy")
plt.plot(times_fs, E_kin, color='purple', label="Kinetic energy")
plt.plot(times_fs, E_pot1, color='blue', label="Potential energy state 1")
plt.plot(times_fs, E_pot2, color='lightblue', label="Potential energy state 2")
plt.plot(times_fs, E_C, color='lightgreen', label="Coupling energy")
plt.axhline(E_tot[0], color="gray", ls="--", label="Initial energy")

plt.xlabel("Time [fs]")
plt.ylabel("Energy [Ha]")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("Energies.pdf")
plt.show()


"""
Plotting the running average
"""
P1_avg = np.zeros_like(P1)
P2_avg = np.zeros_like(P2)

P1_avg[0] = P1[0]
P2_avg[0] = P2[0]

P1_avg[1:] = (cumulative_trapezoid(P1, times_fs) / times_fs[1:])
P2_avg[1:] = (cumulative_trapezoid(P2, times_fs) / times_fs[1:])

plt.figure(figsize=(10, 5))
plt.plot(times_fs, P1, color='lightblue', alpha=0.25, label=r"Population 1")
plt.plot(times_fs, P2, color='purple',alpha=0.25, label=r"Population 2")
plt.plot(times_fs, P1_avg, color='blue', lw=1, label=r"Time-averaged population 1")
plt.plot(times_fs, P2_avg, color='purple', lw=1, label=r"Time-averaged population 2")
plt.xlabel('Time [fs]')
plt.ylabel('Population')
plt.ylim(0, 1)
plt.legend()
plt.tight_layout()
plt.show()