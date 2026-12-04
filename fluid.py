import numpy as np
import precice


# PARAMETRES

Lx, Ly, H = 0.1, 0.1, 1.0
force_moyenne = 50000.0          # force totale moyenne selon x (N)
fluctuation = 0.5              # partie aléatoire : +/- 50 % de la force moyenne
k = 1000.0                     # force par mètre de déplacement, en chaque point (N/m)


# MAILLAGE FLUIDE DE L'INTERFACE

points = []
for y in np.linspace(-Ly/2, Ly/2, 10):
    for z in np.linspace(0.0, H, 40):
        points.append([-Lx/2, y, z])
points = np.array(points)
n = len(points)

np.random.seed(4)
# points de la face avant x = -Lx/2 : 6 en largeur, 26 en hauteur
# ils ne coïncident pas avec les noeuds de la structure : c'est preCICE qui fait la correspondance (mapping)

participant = precice.Participant("Fluid", "precice-config.xml", 0, 1)
ids = participant.set_mesh_vertices("Fluid-Mesh", points)
participant.initialize()


# BOUCLE EN TEMPS

d = np.zeros((n, 3))           # déplacement de la paroi reçu de la structure (au départ : au repos)

while participant.is_coupling_ongoing():
    dt = participant.get_max_time_step_size()

    f = np.zeros((n, 3))
    f[:, 0] = force_moyenne / n * (1 + fluctuation * np.random.uniform(-1, 1, n))
    f = f - k * d

    # effort = partie moyenne + partie aléatoire (selon x), moins un rappel proportionnel au déplacement
   

    participant.write_data("Fluid-Mesh", "Force", ids, f)
    participant.advance(dt)
    d = participant.read_data("Fluid-Mesh", "Displacement", ids, 0.0)

participant.finalize()