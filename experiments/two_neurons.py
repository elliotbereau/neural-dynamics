

## Imports

import numpy as np
import scipy.linalg as lng
import matplotlib.pyplot as plt
import numpy.random as rd
from scipy.integrate import odeint, quad
from scipy.optimize import fsolve
from matplotlib import cm


## functions


def Phi_1(x):
    """
    Modulation ReLU. Maximum artificiel à 1000 pour éviter les overflow.
    """
    y = x.copy()
    for i in range(y.size):
        y[i] = min(max(x[i],0),1000)
    return y

def Phi_2(x,b=1):
    """
    Modulation logistique
    """
    return 1/(1+np.exp(-b*x))


def f_1(s, t, W, B):
    """
    champ de vecteur pour odeint avec ReLU
    """
    return -l*s + Phi_1(np.dot(W,s)+B)


def f_1_s(s, W, B):
    """
    champ de vecteur sans le temps pour trouver les états stationnaire avec ReLU
    """
    return -l*s + Phi_1(np.dot(W,s)+B)


def f_2(s, t, W, B, b):
    """
    champ de vecteur pour odeint avec la logistique
    """
    return -l*s + Phi_2(np.dot(W,s)+B, b)


def f_2_s(s, W, B, b):
    """
    champ de vecteur sans le temps pour trouver les états stationnaire avec la logistique
    """
    return -l*s + Phi_2(np.dot(W,s)+B, b)

def find_equ_1(param, rg=[2,2]):
    """
    Pour trouver les points stationnaires avec ReLU
    """
    L = []
    W, B = param
    for i in np.linspace(0,rg[0],10):
        for j in np.linspace(0,rg[1],10):
            eq = fsolve(f_1_s, [i,j], args=(W,B))
            if np.max(np.abs(f_1_s(eq, W,B))) < 0.001:
         # and new(list(eq),L)
                L.append(eq)
    return L


def find_equ_2(param, rg=[2.5,2.5]):
    """
    Pour trouver les points stationnaires avec la logistique
    """
    L = []
    W, B, b = param
    for i in np.linspace(0,rg[0],10):
        for j in np.linspace(0,rg[1],10):
            eq = fsolve(f_2_s, [i,j], args=(W,B,b))
            if np.max(np.abs(f_2_s(eq, W,B,b))) < 0.001:
                 # and new(list(eq),L)
                L.append(eq)
    return L

def plot_traj(l, W, B, b, rg=1, pts=10):
    """
    Affiche trajectoires partant de 100 points (i,j) placés sur une grille dans le carré [0,2]x[0,2]
    """

    equs_1 = find_equ_1((W, B), rg=[2*rg,2*rg])
    equs_2 = find_equ_2((W, B,b), rg=[2*rg,2*rg])


    fig, ax = plt.subplots(1,2)

    for i in range(10):
        for j in range(10):
            s0 = np.array([2*i/10*rg,2*j/10*rg])

            s = odeint(f_1, s0, t, args=(W, B))
            ax[0].plot(s[:,0],s[:,1])
            ax[0].plot(s[-1,0],s[-1,1],"*r")

            s = odeint(f_2, s0, t, args=(W, B, b))
            ax[1].plot(s[:,0],s[:,1])
            ax[1].plot(s[-1,0],s[-1,1],"*r")

    for eq in equs_1:
        ax[0].plot(eq[0],eq[1],"*r")

    for eq in equs_2:
        ax[1].plot(eq[0],eq[1],"*r")

    fig.show()

    return None


## Grille de temps

T = 200
nt = 5000
t = np.linspace(0,T,nt)


## Exemples

# Cas 1 : auto-inhibition et inter-excitations
l = 1
W = np.array([[-2,1],[1,-2]])
B = np.array((1,2))

plot_traj(l, W, B, 1)


# Cas 2 : auto-inhibition et forte inter-excitations
l = 1
W = np.array([[-1,3],[3,-1]])
B = np.array((1,1))

plot_traj(l, W, B, 1)



# Cas 3 : auto-excitation et inter-inhibition
l = 1
W = np.array([[0.5,-1],[-1,0.5]])
B = np.array((1,1))


plot_traj(l, W, B, 1)



# Cas 4 : auto-excitation et forte inter-inhibition
l=1
W = np.array([[0.5,-3],[-3,0.5]])
B = np.array((1,1))

plot_traj(l, W, B, 1)



# Cas 5 : auto-excitation et inter-inhibition equilibrée avec inhibition extérieure
l=1/15
W = np.array([[1.6,-1.9],[-1.9,1.6]])
B = np.array((-11.4,-11.4))

plot_traj(l, W, B, 0.25, rg=10, pts=20)




