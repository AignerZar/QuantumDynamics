"""Code for Quantum dynamics, wavepacket propagation

@author: Zarah Aigner

Sources: https://journals.aps.org/pre/pdf/10.1103/PhysRevE.110.034207
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from scipy.integrate import trapezoid
from scipy.sparse import diags, identity
from scipy.sparse.linalg import splu

from matplotlib.animation import FuncAnimation, PillowWriter # animation libraries

# csv file 
data = Path("/Users/zarahaigner/Documents/Masterarbeit/Codes/HCl/quantum_dynamics/Li_He.csv")

state_index = 3

columns = [
    "E_Omega1_2_root1_Ha",
    "E_Omega1_2_root2_Ha",
    "E_Omega1_2_root3_Ha",
    "E_Omega3_2_root1_Ha",
]

df = pd.read_csv(data).sort_values("R_bohr")
R_data = df["R_bohr"].to_numpy(dtype=float)
E_data = df[columns[state_index]].to_numpy(dtype=float)



# Grid and Curves
n_states = 4 #number of PECs
N = 4000 #number of gridpoints

R = np.linspace(R_data[0], R_data[-1], N) #spatial grid
dR = R[1] - R[0] #grid spacing
V = CubicSpline(R_data, E_data)(R)

# constants
amu_to_me = 1822.888486 #atomic units
m_he = 4.002602 #atomic units, https://physics.nist.gov/cgi-bin/Compositions/stand_alone.pl?ele=he
m_li = 6.941 #atomic units, https://physics.nist.gov/PhysRefData/Handbook/Tables/lithiumtable1.htm

mu = (m_he * m_li) / (m_he + m_li) * amu_to_me

R_e = R[np.argmin(V)] #equilibrium position
V_min = V[np.argmin(V)] 
V_rel = V - V_min #displacing the curve so we are at 0 

fs_to_au = 41.3413745758
dT_fs = 0.2 # fs 
T_final_fs = 500.0 # fs



"""
Initial Gaussian Wavepacket 
"""
R_0 = R_e + 0.3 # displacing 
sigma = 0.5
p0 = 0.8 #a.u., initial momentum

psi = np.exp(-(R-R_0)**2 / (4 * sigma**2)).astype(complex) #initial wavepacket
psi = psi * np.exp(1j * p0 * (R-R_0)) #wavepacket propagates with momentum
psi = psi / (np.sqrt(np.sum(np.abs(psi)**2)*dR)) #normalizing the wavepacket

"""
CAP: Complex absorbing potential, https://doi.org/10.1039/b101900g , using quadratic potential-------------------------------------------------------
"""
R_cap = R[0] + 0.8*(R[-1]-R[0]) #initial definition -> vary for better feeling
W = np.zeros_like(R)
boundary = R > R_cap
W[boundary] = 0.005 * ((R[boundary] - R_cap)**2).astype(complex)

R_cut = R_e + 0.5 * (R_cap - R_e)
inbound = R <= R_cut

"""
Propagation of the wave packet--------------------------------------------------------------------------------------------------------------------
"""
# Hamiltonian 
D2 = diags([np.ones(N - 1), -2 * np.ones(N), np.ones(N - 1)], offsets=[-1, 0, 1], format="csc") / dR**2 #csc format for better computaation
T = (-1 / (2 * mu)) * D2 #kinetic part
H = T + diags(V_rel, offsets=0, format="csc") #hamiltonian
H_cap = H - 1j*diags(W, 0, format="csc") #hamiltonian with the cap correction

# Time propagation -> Cranck nicolson 
n_steps = int(round(T_final_fs / dT_fs))
dT_au = dT_fs * fs_to_au
times_fs = np.arange(n_steps + 1) * dT_fs

I = identity(N, dtype=complex, format="csc")
A = (I + 0.5j * dT_au * H_cap).tocsc()
B = (I - 0.5j * dT_au * H_cap).tocsc()
solver = splu(A)

# saving values, initilizing storage
norm = np.zeros(n_steps+1)
mean_R = np.full(n_steps+1, np.nan)
width_R = np.full(n_steps+1, np.nan)
P_inside = np.zeros(n_steps+1)
snapshot_steps = {0, n_steps//2, n_steps}
snapshots = {}

# animation values -> not storing all would be way too much
frame_stride = max(1, n_steps // 120)
animation_densities = []
animation_times = []
animation_means = []

for step in range(n_steps+1):
    density = np.abs(psi)**2
    norm[step] = np.sum(density)*dR
    P_inside[step] = np.sum(density[inbound])*dR

    if norm[step] > 1e-12:
        mean_R[step] = np.sum(R*density)*dR/norm[step]
        variance = np.sum((R-mean_R[step])**2*density)*dR/norm[step]
        width_R[step] = np.sqrt(max(variance, 0))

    if step in snapshot_steps:
        snapshots[step] = density.copy()
    if step % frame_stride == 0 or step == n_steps:
        animation_densities.append(density.copy())
        animation_times.append(times_fs[step])
        animation_means.append(mean_R[step])
    if step < n_steps:
        psi = solver.solve(B @ psi)


"""
Plotting -> Plotting lines where produced with ChatGPT -> faster than writing by hand
"""
plt.figure(figsize=(9, 4))
plt.plot(R, V_rel, label=r"SOC-potentials (corrected)")
plt.axvline(R_e, color="lightblue", ls="--", label="potentialminimum")
plt.axvline(R_cut, color="lightgreen", ls=":", label=r"$R_\mathrm{cut}$")
plt.axvline(R_cap, color="purple", ls="--", label="start of CAP area")
plt.xlabel(r"R [Bohr]"); plt.ylabel(r"$V-V_\mathrm{min}$ [Ha]")
plt.legend(); plt.tight_layout()

plt.figure(figsize=(9, 4))
for step in sorted(snapshots):
    plt.plot(R, snapshots[step], label=f"t={times_fs[step]:.1f} fs")
plt.xlabel(r"R [Bohr]"); plt.ylabel(r"|$\psi(R,t)|^2$ [1/Bohr]")
plt.legend(); plt.tight_layout()


"""
Plotting the animation
"""
fig, (ax_pot, ax_density) = plt.subplots(2, 1, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [1, 1.2]})

ax_pot.plot(R, V_rel, color="black", lw=1.5, label="SOC potential, initial momentum p0=0.8")
ax_pot.axvline(R_e, color="gray", ls="--", label="potential minimum")
ax_pot.axvspan(R_cap, R[-1], color="purple", alpha=0.10, label="CAP area")

point, = ax_pot.plot([], [], "ro", ms=7, label=r"$\langle R\rangle(t)$")
ax_pot.set_ylabel("V - V_min [Ha]")
ax_pot.legend(loc="best")

wave_line, = ax_density.plot([], [], color="tab:blue", lw=2,
                             label=r"$|\psi(R,t)|^2$")
ax_density.axvspan(R_cap, R[-1], color="purple", alpha=0.10)
ax_density.axvline(R_e, color="gray", ls="--")
ax_density.set_xlim(R[0], R[-1])

max_density = max(float(np.max(d)) for d in animation_densities)
ax_density.set_ylim(0, max(1e-10, 1.1 * max_density))
ax_density.set_xlabel("R [Bohr]")
ax_density.set_ylabel(r"$|\psi(R,t)|^2$ [1/Bohr]")
ax_density.legend(loc="best")

title = fig.suptitle("")

def update(frame):
    wave_line.set_data(R, animation_densities[frame])
    center = animation_means[frame]
    if np.isfinite(center):
        point.set_data([center], [np.interp(center, R, V_rel)])
    else:
        point.set_data([], [])
    remaining_norm = np.sum(animation_densities[frame]) * dR
    title.set_text(
        f"Li-He, State {state_index} | "
        f"t = {animation_times[frame]:.1f} fs | norm = {remaining_norm:.3f}"
    )
    return wave_line, point, title

ani = FuncAnimation(fig, update, frames=len(animation_times),
                    interval=100, repeat=True, blit=False)
fig.tight_layout(rect=[0, 0, 1, 0.95])


output_gif = Path(__file__).resolve().parent / f"Li_He_state_{state_index}_CAP.gif"
ani.save(output_gif, writer=PillowWriter(fps=10))
print(f"Animation saved: {output_gif}")
valid_means = np.asarray(animation_means, dtype=float)
valid_means = valid_means[np.isfinite(valid_means)]

plt.figure(figsize=(9, 5))

plt.plot(times_fs, norm, label="Norm with CAP")
plt.axhline(1.0, color="red", linestyle="--",
            label="Initial Norm = 1")

plt.xlabel("Time [fs]")
plt.ylabel(r"$N(t)=\int |\psi(R,t)|^2\,dR$")

plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()
