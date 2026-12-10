'''Shared functions for the S5 neural-dynamics project.'''

import numpy as np
import scipy.stats as st
from scipy.integrate import odeint
from scipy.sparse import diags

import matplotlib.pyplot as plt

#########
# L2 norm
#########
def normeL2(g,dt):
    """Compute the sampled L2 norm of vector-valued functions.

    The input dimensions are batch, time sample, and output coordinate.
    """

    return np.sqrt( np.sum( np.linalg.norm(g, axis = 2)**2, axis = 1) * dt )

#########
# ReLU and logistic activation functions and derivatives
#########

relu = lambda x : np.maximum(x,0)

logit = lambda x, beta : 1/(1+np.exp(-beta*x))

logitprime = lambda x, beta : beta * logit(x, beta) * (1 - logit(x, beta))

#########
# Target vector field used in optimisation
#########

n = 10

# Precompute A and R
R = np.array([9 - 80/n - abs(i+1-n/2)/n for i in range(n)])
A = diags([np.ones(n-1), -2*np.ones(n), np.ones(n-1)], [1,0,-1], format='csr')

def xi(y, t):
    """Apply xi row-wise. Accept inputs with shape (n,) or (m, n)."""

    y = np.asarray(y)

    # Convert a one-dimensional state to shape (1, n)
    squeezed = False
    if y.ndim == 1:
        y = y[None, :]        # shape = (1,n)
        squeezed = True

    # Sum each row
    s = np.sum(y, axis=1)       # (m,)
    C = (R - s[:,None]/2) * y   # (m,n)

    out = y @ A + C             # (m,n)

    # Return a vector when the input was one-dimensional
    if squeezed:
        return out[0]
    return out



#########
# Two-dimensional phase-plane plots
#########

def phase_relu(lam = 1., W = [1.,0.,0.,1.], B = [0.,0.], smax = 1.):
    W = np.reshape(W, (2,2))

    # Dynamics
    f = lambda S: -lam * S + relu(W @ S + B)
    # Grid for S1 and S2
    s1 = np.linspace(0, smax, 21)
    s2 = np.linspace(0, smax, 21)
    S1, S2 = np.meshgrid(s1, s2)

    # Stack the S1 and S2 grid coordinates into a state matrix
    S = np.stack([S1.ravel(), S2.ravel()], axis=1)  # Shape: (21*21, 2)

    # Evaluate f(S) at each grid point
    f_S = np.array([f(s) for s in S])  # Shape: (21*21, 2)


    # Reshape U and V to match the grid
    U = f_S[:, 0].reshape(S1.shape)
    V = f_S[:, 1].reshape(S1.shape)
    #print(U)

    # Plot the vector field
    plt.quiver(S1, S2, U, V, color='blue')
    plt.xlabel('S1')
    plt.ylabel('S2')
    plt.title('Vector field of f(S)')
    plt.grid()
    plt.show()

#########

def phase_logit(lam = 1., beta = 1,  W = [1.,0.,0.,1.], B = [0.,0.], smax = 1.):
    W = np.reshape(W, (2,2))

    # Dynamics
    f = lambda S: -lam * S + logit(W @ S + B, beta)
    # Grid for S1 and S2
    s1 = np.linspace(0, smax, 21)
    s2 = np.linspace(0, smax, 21)
    S1, S2 = np.meshgrid(s1, s2)

    # Stack the S1 and S2 grid coordinates into a state matrix
    S = np.stack([S1.ravel(), S2.ravel()], axis=1)  # Shape: (21*21, 2)

    # Evaluate f(S) at each grid point
    f_S = np.array([f(s) for s in S])  # Shape: (21*21, 2)


    # Reshape U and V to match the grid
    U = f_S[:, 0].reshape(S1.shape)
    V = f_S[:, 1].reshape(S1.shape)
    #print(U)

    # Plot the vector field
    plt.quiver(S1, S2, U, V, color='blue')
    plt.xlabel('S1')
    plt.ylabel('S2')
    plt.title('Vector field of f(S)')
    plt.grid()
    plt.show()

#########
# Two-dimensional trajectory plots
#########

def trace2D(trajectoire, t):
    """Plot a two-dimensional trajectory over time and in phase space."""
    # Plot the time evolution
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(t, trajectoire[:, 0], label='S1(t)')
    plt.plot(t, trajectoire[:, 1], label='S2(t)')
    plt.xlabel('t')
    plt.ylabel('S(t)')
    plt.title('Time evolution of S(t)')
    plt.legend()
    plt.grid()

    # Plot the trajectory in phase space
    plt.subplot(1, 2, 2)
    plt.plot(trajectoire[:, 0], trajectoire[:, 1], color='red')
    plt.scatter(trajectoire[0,0], trajectoire[0,1], color='green', label='Initial condition')
    plt.xlabel('S1')
    plt.ylabel('S2')
    plt.title('Phase-plane trajectory')
    plt.legend()
    plt.grid()

    plt.tight_layout()
    plt.show()

def trace2D_multiple(trajectoires):
    """Plot multiple trajectories in phase space."""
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
# Euclidean norms of vector fields
#########

def norme_relu(lam = 1., W = [1.,0.,0.,1.], B = [0.,0.], smax = 1., levels = 20):
    """Plot contours of the squared vector-field norm for ReLU activation."""
    W = np.reshape(W, (2,2))

    # Dynamics
    f = lambda S: -lam * S + relu(W @ S + B)
    # Grid for S1 and S2
    s1 = np.linspace(0, smax, 21)
    s2 = np.linspace(0, smax, 21)
    S1, S2 = np.meshgrid(s1, s2)

    # Stack the S1 and S2 grid coordinates into a state matrix
    S = np.stack([S1.ravel(), S2.ravel()], axis=1)  # Shape: (21*21, 2)

    # Evaluate f(S) at each grid point
    f_S = np.array([f(s) for s in S])  # Shape: (21*21, 2)


    # Reshape U and V to match the grid
    U = f_S[:, 0].reshape(S1.shape)
    V = f_S[:, 1].reshape(S1.shape)

    Z = U**2 + V**2

    # Tracer les courbes de niveau
    plt.contour(S1, S2, Z, levels=levels, cmap='viridis')
    plt.xlabel('S1')
    plt.ylabel('S2')
    plt.title('Euclidean norm of f(S) with logistic activation')
    plt.colorbar(label='||f(S)||^2')
    plt.show()


def norme_logit(lam = 1., beta = 1,  W = [1.,0.,0.,1.], B = [0.,0.], smax = 1., levels = 20):
    W = np.reshape(W, (2,2))

    # Dynamics
    f = lambda S: -lam * S + logit(W @ S + B, beta)
    # Grid for S1 and S2
    s1 = np.linspace(0, smax, 21)
    s2 = np.linspace(0, smax, 21)
    S1, S2 = np.meshgrid(s1, s2)

    # Stack the S1 and S2 grid coordinates into a state matrix
    S = np.stack([S1.ravel(), S2.ravel()], axis=1)  # Shape: (21*21, 2)

    # Evaluate f(S) at each grid point
    f_S = np.array([f(s) for s in S])  # Shape: (21*21, 2)


    # Reshape U and V to match the grid
    U = f_S[:, 0].reshape(S1.shape)
    V = f_S[:, 1].reshape(S1.shape)
    Z = U**2 + V**2

   # Tracer les courbes de niveau
    plt.contour(S1, S2, Z, levels=levels, cmap='viridis')
    plt.xlabel('S1')
    plt.ylabel('S2')
    plt.title('Euclidean norm of f(S) with logistic activation')
    plt.colorbar(label='||f(S)||^2')
    plt.show()
