import time
import numpy as np
import ufl
import precice
from mpi4py import MPI

from dolfinx import mesh, fem
from dolfinx.fem.petsc import assemble_matrix
from petsc4py import PETSc


# PROBLEME POSE

Lx, Ly, H = 0.1, 0.1, 1.0
E, nu, rho = 210e9, 0.3, 7800.0

domain = mesh.create_box(MPI.COMM_SELF, [[-Lx/2, -Ly/2, 0.0], [Lx/2, Ly/2, H]],  [6, 6, 60])
# MPI.COMM_SELF fait référence au fait que ce calcul de maillage se fait indépendamment de tout autre calcul :
# le processus qui exécute ce code construit tout le maillage de A à Z
# en contrepartie, MPI.COMM_WORLD découpe le maillage entre tous les processus qui exécutent ce code :
# avec 2 processus, chacun en reçoit une moitié ; ici, en séquentiel, c'est arbitraire

V = fem.functionspace(domain, ("Lagrange", 2, (3,)))
# on indique ici uniquement quel type de fonctions de forme on utilise : dans ce cas des polynômes
# de degré 2, vectoriels (3 composantes : ux, uy, uz)

u = ufl.TrialFunction(V)   # fonction inconnue (déplacement à déterminer)
v = ufl.TestFunction(V)    # fonction test (ou virtuelle), pour la formulation faible

mu = E / (2 * (1 + nu))
lam = E * nu / ((1 + nu) * (1 - 2 * nu))


def epsilon(w):
    return ufl.sym(ufl.grad(w))


def sigma(w):
    return 2 * mu * epsilon(w) + lam * ufl.tr(epsilon(w)) * ufl.Identity(3)


# CONDITIONS AUX LIMITES : ENCASTREMENT (z = 0) ET FACE AVANT CHARGEE (x = -Lx/2)

def bas(x):
    return np.isclose(x[2], 0.0)


facets_bas = mesh.locate_entities_boundary(domain, 2, bas)
domain.topology.create_connectivity(2, 3)
facets_avant = np.setdiff1d(mesh.exterior_facet_indices(domain.topology), facets_bas)

# elles renvoient les indices des faces qui se trouvent à z = 0 (encastrées) et à x = -Lx/2 (face avant,
# celle qui reçoit les forces du fluide) ; le 2 est la dimension des faces (des triangles)

noeuds_bas = fem.locate_dofs_topological(V, 2, facets_bas)
noeuds_avant = fem.locate_dofs_topological(V, 2, facets_avant)
# en parcourant ces faces, cette fonction cherche les degrés de liberté associés et les regroupe en blocks,
# par exemple (ux1, uy1, uz1) ; elle renvoie les indices de ces blocks. Au total il y a N ddl, donc N/3 blocks.
# le ddl de la composante c du block b a pour indice 3 * b + c

bc = fem.dirichletbc(np.zeros(3), noeuds_bas, V)
# encastrement : déplacement (0, 0, 0) imposé sur les blocks du bas
# contrairement à la version modale, on ne retire pas les ddl fixés des matrices à la main (dofs_free) :
# dolfinx remplace leurs lignes et colonnes par celles de l'identité au moment de l'assemblage


# MATRICES

alpha, beta_R = 1.0, 1e-5      # amortissement de Rayleigh C = alpha M + beta_R K
gamma, beta = 0.5, 0.25        # Newmark (accélération moyenne)
dt_solveur = 1e-2              # pas de temps souhaité par le solide (<= time-window-size de precice-config.xml)
dt = dt_solveur                # pas de temps effectif, peut être réduit par preCICE (fin de fenêtre)

# amortissement de Rayleigh : modèle arbitraire des frottements internes et autres amortissements
# non causés par le fluide (l'amortissement dû au fluide est déjà dans les forces qu'il envoie)



m_form = rho * ufl.inner(u, v) * ufl.dx
k_form = ufl.inner(sigma(u), epsilon(v)) * ufl.dx
c_form = alpha * m_form + beta_R * k_form


t0 = time.perf_counter()
M = assemble_matrix(fem.form(m_form), bcs=[bc])
M.assemble()
K = assemble_matrix(fem.form(k_form), bcs=[bc], diag=0.0)
K.assemble()
C = assemble_matrix(fem.form(c_form), bcs=[bc], diag=0.0)
C.assemble()
# les trois matrices sont assemblées avec l'encastrement : les lignes et colonnes des ddl fixés sont mises à zéro
# M garde un 1 sur la diagonale de ces ddl, K et C un 0 (diag=0.0), pour que la somme A ait exactement 1

def assembler_A(dt):
    # A = M + gamma dt C + beta dt^2 K dépend de dt : à refaire (assemblage + LU) dès que dt change
    A = M.copy()
    A.axpy(gamma * dt, C)
    A.axpy(beta * dt**2, K)
    A.assemble()
    ksp = PETSc.KSP().create(domain.comm)
    ksp.setOperators(A)
    ksp.setType("preonly")         # pas d'itérations : on applique directement le préconditionneur...
    ksp.getPC().setType("lu")      # ... qui est une factorisation LU exacte
    ksp.setUp()                    # factorisation LU faite ici, réutilisée ensuite à chaque ksp.solve
    return A, ksp


solveurs = {}
# cache des factorisations, une par valeur de dt : en pratique deux au plus, le pas normal dt_solveur
# et le reste de fin de fenêtre si dt_solveur ne divise pas time-window-size ; chaque LU coûte ~15-20 s,
# on ne la refait donc pas à chaque changement de dt mais une seule fois par valeur de dt


def solveur_pour(dt):
    cle = round(dt, 12)            # l'arrondi évite une nouvelle factorisation pour un écart d'arrondi sur dt
    if cle not in solveurs:
        solveurs[cle] = assembler_A(dt)
    return solveurs[cle]


A, ksp = solveur_pour(dt)
t_prep = time.perf_counter() - t0   # assemblage + factorisation



x = A.createVecRight()
tmp_C = A.createVecLeft()
tmp_K = A.createVecLeft()

b = A.createVecLeft()
solution = A.createVecRight()



coordonnees = V.tabulate_dof_coordinates()
# cette fonction renvoie un tableau (Nddl/3, 3) qui contient les coordonnées de totu les ddl rangées par blocks


participant = precice.Participant("Solid", "precice-config.xml", 0, 1)

ids = participant.set_mesh_vertices("Solid-Mesh", coordonnees[noeuds_avant])

# coordonnees[noeuds_avant] : les 3 coordonnées de chaque block de la face avant
# c'est ce que demande preCICE, les points d'interface et leurs coordonnées


participant.initialize()


# RESOLUTION TEMPORELLE : NEWMARK SUR LE SYSTEME COMPLET M U'' + C U' + K U = F
# la logique : on prédit le déplacement et la vitesse au pas n+1 avec ce qu'on connaît au pas n,
# on en déduit l'accélération au pas n+1 en écrivant l'équation à ce pas, puis on corrige

n = 3 * len(coordonnees)       # nombre de ddl
U = np.zeros(n)                # déplacement
Ud = np.zeros(n)               # vitesse
Udd = np.zeros(n)              # accélération
u_max = 0.0
v_max = 0.0
w_max = 0.0
t_solide = 0.0   # temps passé dans le calcul solide pendant la boucle
t_boucle = time.perf_counter()

while participant.is_coupling_ongoing():

    if participant.requires_writing_checkpoint():
        checkpoint = (U.copy(), Ud.copy(), Udd.copy())
    # couplage implicite : on sauvegarde l'état au début de la fenêtre, pour pouvoir la refaire

    dt = min(dt_solveur, participant.get_max_time_step_size())
    # on repart toujours de dt_solveur : preCICE peut imposer un pas plus petit (fin de fenêtre),
    # mais dt doit pouvoir revenir à dt_solveur au pas suivant

    A, ksp = solveur_pour(dt)
    # si dt a changé, on prend la factorisation de A correspondant à ce dt (assemblée au premier besoin)

    f = participant.read_data("Solid-Mesh", "Force", ids, dt)
    # forces nodales du fluide (N), un vecteur (fx, fy, fz) par point de la face avant
    F = np.zeros(n)
    F[3 * noeuds_avant + 0] = f[:, 0]
    F[3 * noeuds_avant + 1] = f[:, 1]
    F[3 * noeuds_avant + 2] = f[:, 2]

    # efforts nodaux : nuls partout sauf sur les ddl de la face avant

    t1 = time.perf_counter()
    # prédiction
    U_pred = U + dt * Ud + dt**2 * (0.5 - beta) * Udd
    Ud_pred = Ud + dt * (1 - gamma) * Udd

    # nouvelle accélération : A U'' = F - C Ud_pred - K U_pred
    
    # Calcul de C @ Ud_pred
    x.array[:] = Ud_pred
    C.mult(x, tmp_C)

    # Calcul de K @ U_pred
    x.array[:] = U_pred
    K.mult(x, tmp_K)

    # Construction du second membre
    b.array[:] = F - tmp_C.array - tmp_K.array

    # Accélération nulle sur les ddl encastrés
    for c in range(3):
        b.array[3 * noeuds_bas + c] = 0.0

    # Résolution PETSc
    ksp.solve(b, solution)

    Udd = solution.array.copy()

    # correction
    U = U_pred + beta * dt**2 * Udd
    Ud = Ud_pred + gamma * dt * Udd
    
    t_solide += time.perf_counter() - t1
    participant.write_data("Solid-Mesh", "Displacement", ids, U.reshape(-1, 3)[noeuds_avant])
    # U.reshape(-1, 3) : une ligne (ux, uy, uz) par block ; on envoie les lignes de la face avant
    participant.advance(dt)

    if participant.requires_reading_checkpoint():
        U, Ud, Udd = (a.copy() for a in checkpoint)
        continue
    # fenêtre non convergée : preCICE la fait refaire, on repart de l'état sauvegardé

    u_max = max(u_max, np.abs(U[0::3]).max())   # U[0::3] : toutes les composantes ux
    v_max = max(v_max, np.abs(U[1::3]).max())   # U[1::3] : toutes les composantes uy
    w_max = max(w_max, np.abs(U[2::3]).max())   # U[2::3] : toutes les composantes uz

participant.finalize()
t_boucle = time.perf_counter() - t_boucle

print(f"assemblage + factorisation : {t_prep:.3f} s")
print(f"factorisations de A (une par dt rencontré) : {len(solveurs)}")
print(f"calcul solide dans la boucle : {t_solide:.3f} s")
print(f"boucle totale (avec attente fluide) : {t_boucle:.3f} s")

print(f"ux max  {u_max:.4e} m")
print(f"uy max  {v_max:.4e} m")
print(f"uz max  {w_max:.4e} m")


import matplotlib.pyplot as plt

U_vect = U.reshape(-1, 3)
u_norme_max = np.linalg.norm(U_vect, axis=1).max()
amplification = 0.2 * H / u_norme_max if u_norme_max > 0 else 1.0   # déplacement max affiché = 20 % de H
deformee = coordonnees + amplification * U_vect

fig = plt.figure()
ax = fig.add_subplot(projection="3d")
ax.scatter(coordonnees[:, 0], coordonnees[:, 1], coordonnees[:, 2], s=2, c="grey", label="initiale")
ax.scatter(deformee[:, 0], deformee[:, 1], deformee[:, 2], s=4, c="red", label=f"déformée (x{amplification:.0f})")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_zlabel("z")
ax.set_aspect("equal")
ax.legend()
plt.show()
