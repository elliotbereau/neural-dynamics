'''Ensemble des fonctions utiles pour le projet S5 "Neurones" '''

import numpy as np
import scipy.stats as st
from scipy.integrate import odeint
from scipy.sparse import diags

import matplotlib.pyplot as plt

#########
# Norme L2
#########
def normeL2(g,dt):
    """ Calcule la norme L2 de fonctions vectorielles échantillonnée sur un maillage de pas dt 
    En entrée, la première dimension est le nombre de fonctions, la seconde est le résultat de 
    l'échantillonnage et la troisième est la dimension de l'espace d'arrivée de la fonction """
    
    return np.sqrt( np.sum( np.linalg.norm(g, axis = 2)**2, axis = 1) * dt )

#########
# fonctions RELU et LOGIT, LOGIT'
#########

relu = lambda x : np.maximum(x,0)

logit = lambda x, beta : 1/(1+np.exp(-beta*x))

logitprime = lambda x, beta : beta * logit(x, beta) * (1 - logit(x, beta))

#########
# fonctions XI pour le module d'optimisation
#########

n = 10

# pré-calcul de A et de R 
R = np.array([9 - 80/n - abs(i+1-n/2)/n for i in range(n)])
A = diags([np.ones(n-1), -2*np.ones(n), np.ones(n-1)], [1,0,-1], format='csr')

def xi(y, t):
    """ xi appliquée ligne à ligne. Accepte (n,) ou (m,n) """

    y = np.asarray(y)

    # si y est 1D → le transformer en (1,n)
    squeezed = False
    if y.ndim == 1:
        y = y[None, :]        # shape = (1,n)
        squeezed = True

    # somme par ligne
    s = np.sum(y, axis=1)       # (m,)
    C = (R - s[:,None]/2) * y   # (m,n)

    out = y @ A + C             # (m,n)

    # si à l’entrée on avait un vecteur → on renvoie un vecteur
    if squeezed:
        return out[0]
    return out



#########
# plans de phases en 2D
#########

def phase_relu(lam = 1., W = [1.,0.,0.,1.], B = [0.,0.], smax = 1.):
    W = np.reshape(W, (2,2))
  
    # dynamique  
    f = lambda S: -lam * S + relu(W @ S + B)
    # Grille pour S1 et S2
    s1 = np.linspace(0, smax, 21)
    s2 = np.linspace(0, smax, 21)
    S1, S2 = np.meshgrid(s1, s2)

    # Vectorisation : on redimensionne S1 et S2 pour former une matrice de vecteurs S
    S = np.stack([S1.ravel(), S2.ravel()], axis=1)  # Shape: (51*51, 2)

    # Calcul de f(S) pour tous les points en une fois
    f_S = np.array([f(s) for s in S])  # Shape: (51*51, 2)
 

    # On redimensionne U et V pour correspondre à la grille
    U = f_S[:, 0].reshape(S1.shape)
    V = f_S[:, 1].reshape(S1.shape)
    #print(U)

    # Tracer le quiver
    plt.quiver(S1, S2, U, V, color='blue')
    plt.xlabel('S1')
    plt.ylabel('S2')
    plt.title('Champ de vecteurs de f(S)')
    plt.grid()
    plt.show()

#########

def phase_logit(lam = 1., beta = 1,  W = [1.,0.,0.,1.], B = [0.,0.], smax = 1.):
    W = np.reshape(W, (2,2))

    # dynamique  
    f = lambda S: -lam * S + logit(W @ S + B, beta)
    # Grille pour S1 et S2
    s1 = np.linspace(0, smax, 21)
    s2 = np.linspace(0, smax, 21)
    S1, S2 = np.meshgrid(s1, s2)

    # Vectorisation : on redimensionne S1 et S2 pour former une matrice de vecteurs S
    S = np.stack([S1.ravel(), S2.ravel()], axis=1)  # Shape: (51*51, 2)

    # Calcul de f(S) pour tous les points en une fois
    f_S = np.array([f(s) for s in S])  # Shape: (51*51, 2)
 

    # On redimensionne U et V pour correspondre à la grille
    U = f_S[:, 0].reshape(S1.shape)
    V = f_S[:, 1].reshape(S1.shape)
    #print(U)

    # Tracer le quiver
    plt.quiver(S1, S2, U, V, color='blue')
    plt.xlabel('S1')
    plt.ylabel('S2')
    plt.title('Champ de vecteurs de f(S)')
    plt.grid()
    plt.show()

#########
# Tracés en 2D
#########

def trace2D(trajectoire, t):
    """tracés d'une trajectoire 2D en fonction du temps et dans le plan de phases"""
    # Tracé de l'évolution temporelle
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(t, trajectoire[:, 0], label='S1(t)')
    plt.plot(t, trajectoire[:, 1], label='S2(t)')
    plt.xlabel('t')
    plt.ylabel('S(t)')
    plt.title('Évolution temporelle de S(t)')
    plt.legend()
    plt.grid()

    # Tracé de la trajectoire dans le plan de phase
    plt.subplot(1, 2, 2)
    plt.plot(trajectoire[:, 0], trajectoire[:, 1], color='red')
    plt.scatter(trajectoire[0,0], trajectoire[0,1], color='green', label='Condition initiale')
    plt.xlabel('S1')
    plt.ylabel('S2')
    plt.title('Trajectoire dans le plan de phase')
    plt.legend()
    plt.grid()

    plt.tight_layout()
    plt.show()

def trace2D_multiple(trajectoires):
    """tracés de plusieurs trajectoires dans le plan de phases"""
    plt.figure(figsize=(6, 6))

    for i, trajectoire in enumerate(trajectoires):
        plt.plot(trajectoire[:, 0], trajectoire[:, 1]) #, label=f'Trajectoire {i+1}')
        plt.scatter(trajectoire[0,0], trajectoire[0,1]) #, label=f'CI {i+1}')

    plt.xlabel('S1')
    plt.ylabel('S2')
    plt.title('Trajectoires dans le plan de phase')
    # plt.legend()
    plt.grid()
    plt.show()

#########
# Normes euclidienne des fonctions
#########

def norme_relu(lam = 1., W = [1.,0.,0.,1.], B = [0.,0.], smax = 1., levels = 20):
    """travec les courbes de niveah de la norme 2 de la dynamique avec la fonction RELU"""
    W = np.reshape(W, (2,2))
  
    # dynamique  
    f = lambda S: -lam * S + relu(W @ S + B)
    # Grille pour S1 et S2
    s1 = np.linspace(0, smax, 21)
    s2 = np.linspace(0, smax, 21)
    S1, S2 = np.meshgrid(s1, s2)

    # Vectorisation : on redimensionne S1 et S2 pour former une matrice de vecteurs S
    S = np.stack([S1.ravel(), S2.ravel()], axis=1)  # Shape: (51*51, 2)

    # Calcul de f(S) pour tous les points en une fois
    f_S = np.array([f(s) for s in S])  # Shape: (51*51, 2)
 

    # On redimensionne U et V pour correspondre à la grille
    U = f_S[:, 0].reshape(S1.shape)
    V = f_S[:, 1].reshape(S1.shape)
    
    Z = U**2 + V**2

    # Tracer les courbes de niveau
    plt.contour(S1, S2, Z, levels=levels, cmap='viridis')
    plt.xlabel('S1')
    plt.ylabel('S2')
    plt.title('Norme euclidienne de f(S) avec RELU')
    plt.colorbar(label='||f(S)||^2')
    plt.show()


def norme_logit(lam = 1., beta = 1,  W = [1.,0.,0.,1.], B = [0.,0.], smax = 1., levels = 20):
    W = np.reshape(W, (2,2))

    # dynamique  
    f = lambda S: -lam * S + logit(W @ S + B, beta)
    # Grille pour S1 et S2
    s1 = np.linspace(0, smax, 21)
    s2 = np.linspace(0, smax, 21)
    S1, S2 = np.meshgrid(s1, s2)

    # Vectorisation : on redimensionne S1 et S2 pour former une matrice de vecteurs S
    S = np.stack([S1.ravel(), S2.ravel()], axis=1)  # Shape: (51*51, 2)

    # Calcul de f(S) pour tous les points en une fois
    f_S = np.array([f(s) for s in S])  # Shape: (51*51, 2)
 

    # On redimensionne U et V pour correspondre à la grille
    U = f_S[:, 0].reshape(S1.shape)
    V = f_S[:, 1].reshape(S1.shape)
    Z = U**2 + V**2

   # Tracer les courbes de niveau
    plt.contour(S1, S2, Z, levels=levels, cmap='viridis')
    plt.xlabel('S1')
    plt.ylabel('S2')
    plt.title('Norme euclidienne de f(S) avec RELU')
    plt.colorbar(label='||f(S)||^2')
    plt.show()