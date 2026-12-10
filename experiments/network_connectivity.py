

## Imports

import numpy as np
import scipy.linalg as lng
import matplotlib.pyplot as plt
import numpy.random as rd

rd.seed(7)  # Fixed seed for reproducible figures.
from scipy.integrate import odeint, quad
from scipy.optimize import fsolve
from matplotlib import cm


## functions


def dist(i,j,n):
    """
    Circular distance between integer indices on a ring.
    """
    if abs(i-j) < n/2:
        return abs(i-j)
    else :
        return min( abs(i-j-n),abs(i-j+n))

def Phi_1(x):
    y = x.copy()
    for i in range(y.size):
        y[i] = max(x[i],0)
    return y

def Phi_2(x,b=1):
    return 1/(1+np.exp(-b*x))


def f_1(s, t, W, B):
    return -l*s + Phi_1(np.dot(W,s)+B)


def f_1_s(s, W, B):
    return -l*s + Phi_1(np.dot(W,s)+B)


def f_2(s, t, W, B, b):
    return -l*s + Phi_2(np.dot(W,s)+B, b)


def f_2_s(s, W, B, b):
    return -l*s + Phi_2(np.dot(W,s)+B, b)


def plot_n_t(s_1,s_2,n,t):

    neurons = np.arange(n)
    N, T = np.meshgrid(neurons, t)

    fig, ax = plt.subplots(1,2)

    c_1 = ax[0].pcolor(N, T, s_1,  cmap=cm.jet, shading='auto')
    fig.colorbar(c_1, ax=ax[0])
    ax[0].set_title("ReLU activation")
    ax[0].set_xlabel("Neuron index")
    ax[0].set_ylabel("Time")

    c_1 = ax[1].pcolor(N, T, s_2,  cmap=cm.jet, shading='auto')
    fig.colorbar(c_1, ax=ax[1])
    ax[1].set_title("Logistic activation")
    ax[1].set_xlabel("Neuron index")
    ax[1].set_ylabel("Time")


    fig.show()
    return None

def plot_W_B(W, B, Wmin, Wmax) :

     # figsize=(9, 4)
    fig, ax = plt.subplots(1, 2,);
    im = ax[0].imshow(W, cmap="seismic", vmin=Wmin, vmax=Wmax)
    ax[0].set_title("Connectivity matrix W")
    ax[0].set_xlabel("Source neuron j")
    ax[0].set_ylabel("Receiving neuron i")
    # cax = plt.axes([0.46, 0.1, 0.02, 0.8])
    fig.colorbar(im, ax=ax[0])
    ax[1].plot(B)
    ax[1].set_title("External input B_i")
    ax[1].set_xlabel("Neuron index i")
    ax[1].set_ylabel("Input")
    plt.show()

    return None

def plot_all_neurons(s_1, s_2, t):

    fig, ax = plt.subplots(1,2)
    for i in range(s_1.shape[1]):
        ax[0].plot(t,s_1[:,i])
        ax[1].plot(t,s_2[:,i])
    ax[0].set_title("ReLU activation")
    ax[1].set_title("Logistic activation")
    for axis in ax:
        axis.set_xlabel("Time")
        axis.set_ylabel("Activity")
    fig.show()

    return None

def plot_final_state(s_1, s_2):

    fig, ax = plt.subplots(1,2)
    ax[0].plot(np.arange(1,s_1.shape[1]+1),s_1[-1,:])
    ax[1].plot(np.arange(1,s_2.shape[1]+1),s_2[-1,:])
    ax[0].set_title("ReLU activation")
    ax[1].set_title("Logistic activation")
    for axis in ax:
        axis.set_xlabel("Neuron index")
        axis.set_ylabel("Final activity")
    fig.show()

    return None


## Question 1


l = 1
T = 10
nt = 500
t = np.linspace(0,T,nt)
dt = t[1]-t[0]


## Case 1: each neuron connects to k randomly selected neurons with weights sampled uniformly from [-1/k, 1/k].

n=100
k=10

W = np.zeros((n,n))
for i in range(n):
    voisins = set()
    for iteration in range(k):
        j = rd.randint(n)
        while j in voisins:
            j = rd.randint(n)
        voisins.add(j)
        W[i,j] = (1-2*rd.rand())/k

B = np.exp(  -100*(np.arange(0,n)/n -0.5)**2  )

s0 = rd.rand(n)
s_1 = odeint(f_1, s0, t, args=(W, B))
s_2 = odeint(f_2, s0, t, args=(W, B, 1))

plot_all_neurons(s_1, s_2, t)

plot_W_B(W, B, Wmin=-1/k, Wmax=1/k)

plot_final_state(s_1, s_2)

plot_n_t(s_1,s_2,n,t)


## Case 2: positive distance-dependent local connectivity with a Gaussian external input centred on neuron n/2.
n=100

W = np.zeros((n,n))
for j in range(n):
    for i in range(n):
        W[i,j] = np.exp(-0.1*(dist(i,j,n))**2)/10

B = np.exp(  -100*(np.arange(0,n)/n -0.5)**2  )

s0 = 1/3*np.ones((n))+0.001*rd.rand(n)

s_1 = odeint(f_1, s0, t, args=(W, B))
s_2 = odeint(f_2, s0, t, args=(W, B, 1))

plot_all_neurons(s_1, s_2, t)

plot_W_B(W, B, Wmin=-np.max(W), Wmax=np.max(W))

plot_final_state(s_1, s_2)

plot_n_t(s_1,s_2,n,t)


## Case 3: negative distance-dependent local connectivity.
n=100

W = np.zeros((n,n))
for j in range(n):
    for i in range(n):
        W[i,j] = -np.exp(-0.01*(dist(i,j,n))**2)/10
# B = rd.rand(n)
# B = np.exp(  -100*(np.arange(0,100)/100 -0.5)**2  )
B = np.ones((n))

s0 = np.exp(  -100*(np.arange(0,n)/n -0.5)**2  )#rd.rand(n)

s_1 = odeint(f_1, s0, t, args=(W, B))
s_2 = odeint(f_2, s0, t, args=(W, B, 1))


plot_all_neurons(s_1, s_2, t)

plot_W_B(W, B, Wmin=np.min(W), Wmax=-np.min(W))

plot_final_state(s_1, s_2)

plot_n_t(s_1,s_2,n,t)



## Case 4: oscillatory distance-dependent connectivity with a sine profile; the initial state activates neuron 50.
n=100

W = np.zeros((n,n))
for j in range(n):
    for i in range(n):
        W[i,j] = -10/n+10/n*np.sin(dist(i,j,n)/n*4*np.pi)
# B = rd.rand(n)
# B = np.exp(  -100*(np.arange(0,100)/100 -0.5)**2  )
B = np.ones((n))


s0 = np.zeros((n))
s0[50]+=0.01


s_1 = odeint(f_1, s0, t, args=(W, B))
s_2 = odeint(f_2, s0, t, args=(W, B, 4))

plot_all_neurons(s_1, s_2, t)

plot_W_B(W, B, Wmin=np.min(W), Wmax=-np.min(W))

plot_final_state(s_1, s_2)

plot_n_t(s_1,s_2,n,t)



## Case 5: oscillatory distance-dependent connectivity with a cosine profile; the initial state activates neuron 20.
n=100

W = np.zeros((n,n))
for j in range(n):
    for i in range(n):
        W[i,j] = -10/n+10/n*np.cos(dist(i,j,n)/n*4*np.pi)
# B = rd.rand(n)
# B = np.exp(  -100*(np.arange(0,100)/100 -0.5)**2  )
B = np.ones((n))


s0 = np.zeros((n))
s0[20]+=0.01


s_1 = odeint(f_1, s0, t, args=(W, B))
s_2 = odeint(f_2, s0, t, args=(W, B, 4))

plot_all_neurons(s_1, s_2, t)

plot_W_B(W, B, Wmin=np.min(W), Wmax=-np.min(W))

plot_final_state(s_1, s_2)

plot_n_t(s_1,s_2,n,t)





## Case 6: rapidly oscillating distance-dependent connectivity with positive and negative weights.
n=100

W = np.zeros((n,n))
for j in range(n):
    for i in range(n):
        W[i,j] = -0.1+0.2*np.cos(dist(i,j,n)/n*8*np.pi)
# B = rd.rand(n)
# B = np.exp(  -100*(np.arange(0,100)/100 -0.5)**2  )
B = np.ones((n))


s0 = rd.rand((n))



s_1 = odeint(f_1, s0, t, args=(W, B))
s_2 = odeint(f_2, s0, t, args=(W, B, 4))

plot_all_neurons(s_1, s_2, t)

plot_W_B(W, B, Wmin=-max(np.max(W),-np.min(W)), Wmax=max(np.max(W),-np.min(W)))

plot_final_state(s_1, s_2)

plot_n_t(s_1,s_2,n,t)




## Case 7: distance-dependent connectivity with an asymmetric shift.
n=100

# Use a longer simulation horizon for this case.
T = 50
nt = 5000
t = np.linspace(0,T,nt)
dt = t[1]-t[0]

W = np.zeros((n,n))
for j in range(n):
    for i in range(n):
        W[i,j] = -5/n+10/n*np.cos(dist(i,j+5,n)/n*2*np.pi)
# B = rd.rand(n)
# B = np.exp(  -100*(np.arange(0,100)/100 -0.5)**2  )
B = np.ones((n))


s0 = rd.rand((n))


s_1 = odeint(f_1, s0, t, args=(W, B))
s_2 = odeint(f_2, s0, t, args=(W, B, 4))

plot_all_neurons(s_1[:,0:n:10], s_2[:,0:n:10], t)

plot_W_B(W, B, Wmin=-max(np.max(W),-np.min(W)), Wmax=max(np.max(W),-np.min(W)))

plot_final_state(s_1, s_2)

plot_n_t(s_1,s_2,n,t)



