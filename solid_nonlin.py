import numpy as np
import ufl
import precice
from mpi4py import MPI
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import splu
from dolfinx import mesh, fem
from dolfinx.fem.petsc import assemble_matrix


# PROBLEME POSE

Lx, Ly, H = 0.1, 0.1, 1.0
E, nu, rho = 210e9, 0.3, 7800.0

domain = mesh.create_box(MPI.COMM_SELF, [[-Lx/2, -Ly/2, 0.0], [Lx/2, Ly/2, H]], [4, 4, 40])
# MPI.COMM_SELF fait référence au fait que ce calcul de maillage se fait indépendamment de tout autre calcul :
# le processus qui exécute ce code construit tout le maillage de A à Z
# en contrepartie, MPI.COMM_WORLD découpe le maillage entre tous les processus qui exécutent ce code :
# avec 2 processus, chacun en reçoit une moitié ; ici, en séquentiel, c'est arbitraire

V = fem.functionspace(domain, ("Lagrange", 2, (3,)))
# on indique ici uniquement quel type de fonctions de forme on utilise : dans ce cas des polynômes
# de degré 2, vectoriels (3 composantes : ux, uy, uz)

u = ufl.TrialFunction(V)   # fonction inconnue (déplacement à déterminer)
v = ufl.TestFunction(V)    # fonction test (ou virtuelle), pour la formulation faible
U_fem = fem.Function(V)    # déplacement courant, connu numériquement


mu = E / (2 * (1 + nu))
lam = E * nu / ((1 + nu) * (1 - 2 * nu))


def E(w):
    F_def = ufl.Identity(3) - ufl.grad(w)
    return 0.5 * (F_def.T * F_def - ufl.Identity(3))


def S(w):
    return 2 * mu * E(w) + lam * ufl.tr(E(w)) * ufl.Identity(3)


def P(w):
    return (ufl.Identity(3) + ufl.grad(w)) * S(w)


 
def epsilon(w):
    return ufl.sym(ufl.grad(w))
 
 
def sigma(w):
    return 2 * mu * epsilon(w) + lam * ufl.tr(epsilon(w)) * ufl.Identity(3)
# epsilon et sigma (petites déformations) ne servent plus qu'à construire l'amortissement de Rayleigh
 


# CONDITIONS AUX LIMITES : ENCASTREMENT (z = 0) ET FACE AVANT CHARGEE (x = -Lx/2)

def bas(x):
    return np.isclose(x[2], 0.0)


def avant(x):
    return np.isclose(x[0], -Lx/2)


facets_bas = mesh.locate_entities_boundary(domain, 2, bas)
facets_avant = mesh.locate_entities_boundary(domain, 2, avant)
# elles renvoient les indices des faces qui se trouvent à z = 0 (encastrées) et à x = -Lx/2 (face avant,
# celle qui reçoit les forces du fluide) ; le 2 est la dimension des faces (des triangles)

noeuds_bas = fem.locate_dofs_topological(V, 2, facets_bas)
noeuds_avant = fem.locate_dofs_topological(V, 2, facets_avant)
# en parcourant ces faces, cette fonction cherche les degrés de liberté associés et les regroupe en blocks,
# par exemple (ux1, uy1, uz1) ; elle renvoie les indices de ces blocks. Au total il y a N ddl, donc N/3 blocks.
# le ddl de la composante c (0, 1, 2 pour x, y, z) du block b a pour indice 3 * b + c

bc = fem.dirichletbc(np.zeros(3), noeuds_bas, V)
# encastrement : déplacement (0, 0, 0) imposé sur les blocks du bas
# contrairement à la version modale, on ne retire pas les ddl fixés des matrices à la main (dofs_free) :
# dolfinx remplace leurs lignes et colonnes par celles de l'identité au moment de l'assemblage


# MATRICES

alpha, beta_R = 1.0, 1e-5      # amortissement de Rayleigh C = alpha M + beta_R K
gamma, beta = 0.5, 0.25        # Newmark (accélération moyenne)
dt = 1e-2                      # doit être égal à time-window-size de precice-config.xml

# amortissement de Rayleigh : modèle arbitraire des frottements internes et autres amortissements
# non causés par le fluide (l'amortissement dû au fluide est déjà dans les forces qu'il envoie)


def to_scipy(A):
    # matrice PETSc -> matrice creuse scipy (on ne garde que les termes non nuls)
    indptr, indices, values = A.getValuesCSR()
    return csr_matrix((values, indices, indptr), shape=A.getSize())


m_form = rho * ufl.inner(u, v) * ufl.dx
f_int_form = ufl.inner(P(U_fem), ufl.grad(v)) * ufl.dx
kt = ufl.derivative(f_int_form , U_fem, u)

f_int_form = fem.form(f_int_form)
k_t_form = fem.form(kt)

k_lin_form = ufl.inner(sigma(u), epsilon(v)) * ufl.dx
c_form = alpha * m_form + beta_R * k_lin_form
 

M = assemble_matrix(fem.form(m_form), bcs=[bc])
M.assemble()
C = assemble_matrix(fem.form(c_form), bcs=[bc], diag=0.0)
C.assemble()
# les trois matrices sont assemblées avec l'encastrement : les lignes et colonnes des ddl fixés sont mises à zéro
# M garde un 1 sur la diagonale de ces ddl, K et C un 0 (diag=0.0), pour que la somme A ait exactement 1
# les bcs doivent être sur les trois : avec dt = 1e-4, la diagonale de beta dt^2 K (~78) est bien plus grande
# que celle de M (~0.07), donc des lignes de K non nulles suffiraient à recoupler les ddl encastrés au reste

M = to_scipy(M)
C = to_scipy(C)

# A = M + gamma dt C + beta dt^2 K, la matrice que Newmark doit inverser à chaque pas
# elle s'écrit comme une somme de matrices déjà assemblées : si dt change, on refait la somme sans réassembler


# factorisation LU de A, faite une seule fois : à chaque pas on résoud A x = b 


# INTERFACE PRECICE


coordonnees = V.tabulate_dof_coordinates()
# cette fonction renvoie un tableau (Nddl/3, 3) qui contient les coordonnées des ddl rangées par blocks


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

while participant.is_coupling_ongoing():

    f = participant.read_data("Solid-Mesh", "Force", ids, dt)
    # forces nodales du fluide (N), un vecteur (fx, fy, fz) par point de la face avant

    F = np.zeros(n)
    F[3 * noeuds_avant + 0] = f[:, 0]
    F[3 * noeuds_avant + 1] = f[:, 1]
    F[3 * noeuds_avant + 2] = f[:, 2]
    # efforts nodaux : nuls partout sauf sur les ddl de la face avant

    # prédiction
    U_pred = U + dt * Ud + dt**2 * (0.5 - beta) * Udd
    Ud_pred = Ud + dt * (1 - gamma) * Udd

    # nouvelle accélération : A U'' = F - C Ud_pred - K U_pred
    second_membre = F - C @ Ud_pred - K @ U_pred
    for c in range(3):
        second_membre[3 * noeuds_bas + c] = 0.0
    # sur les ddl encastrés, A vaut l'identité : un second membre nul y donne une accélération nulle
    Udd = A_lu.solve(second_membre)

    # correction
    U = U_pred + beta * dt**2 * Udd
    Ud = Ud_pred + gamma * dt * Udd

    participant.write_data("Solid-Mesh", "Displacement", ids, U.reshape(-1, 3)[noeuds_avant])
    # U.reshape(-1, 3) : une ligne (ux, uy, uz) par block ; on envoie les lignes de la face avant
    participant.advance(dt)

    u_max = max(u_max, np.abs(U[0::3]).max())   # U[0::3] : toutes les composantes ux
    v_max = max(v_max, np.abs(U[1::3]).max())   # U[1::3] : toutes les composantes uy
    w_max = max(w_max, np.abs(U[2::3]).max())   # U[2::3] : toutes les composantes uz

participant.finalize()

print(f"ux max au cours du calcul : {u_max:.4e} m")
print(f"uy max au cours du calcul : {v_max:.4e} m")
print(f"uz max au cours du calcul : {w_max:.4e} m")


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
