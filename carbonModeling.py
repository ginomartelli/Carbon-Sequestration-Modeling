import numpy as np
import matplotlib.pyplot as plt

# euler implicite : xn+1 = xn + h * f(xn+1)   =>  fi(xn+1) = xn+1 - xn - h * f(xn+1) = 0
# pour CAn : CAn+1 = CAn + h * dCAn+1/dt  =>  f1(CAn+1,CTn+1,CSn+1) = CAn+1 - CAn - h * dCAn+1/dt = 0
# pour CTn : CTn+1 = CTn + h * dCTn+1/dt  =>  f2(CAn+1,CTn+1,CSn+1) = CTn+1 - CTn - h * dCTn+1/dt = 0
# pour CSn : CSn+1 = CSn + h * dCSn+1/dt  =>  f3(CAn+1,CTn+1,CSn+1) = CSn+1 - CSn - h * dCSn+1/dt = 0

# euler explicite : xn+1 = xn + h * f(xn)
# pour CAn : CAn+1 = CAn + h * dCAn/dt
# pour CTn : CTn+1 = CTn + h * dCTn/dt
# pour CSn : CSn+1 = CSn + h * dCSn/dt

# itérations de newton : xn+1 = xn - f(xn)/f'(xn) en 1D

def S(CTn):
    return alpha * CTn *(1 - CTn/k)

def dCA(CAn,CTn,CSn):
    return -S(CTn) + beta * CTn + delta * CSn

def dCT(CAn,CTn,CSn):
    return S(CTn) - beta * CTn - delta * CTn - gamma * CTn

def dCS(CAn,CTn,CSn):
    return gamma * CTn - delta * CSn + delta * CTn


def f1(CAn,CTn,CSn,CAn1,CTn1,CSn1):
    return CAn1 - CAn - h * dCA(CAn1,CTn1,CSn1)

def f2(CAn,CTn,CSn,CAn1,CTn1,CSn1):
    return CTn1 - CTn - h * dCT(CAn1,CTn1,CSn1)

def f3(CAn,CTn,CSn,CAn1,CTn1,CSn1):
    return CSn1 - CSn - h * dCS(CAn1,CTn1,CSn1)

def F(CAn,CTn,CSn,CAn1,CTn1,CSn1):
    return np.array([f1(CAn,CTn,CSn,CAn1,CTn1,CSn1), f2(CAn,CTn,CSn,CAn1,CTn1,CSn1), f3(CAn,CTn,CSn,CAn1,CTn1,CSn1)])

def Jacobian(CAn,CTn,CSn, h):
    J = np.zeros((3, 3))
    J[0,0] = 1
    J[0,1] = -h * (alpha * (-1 + 2*CTn/k) + beta)
    J[0,2] = -h * delta
    J[1,0] = 0
    J[1,1] = 1 - h * (alpha * (1 - 2*CTn/k) - beta - delta - gamma)
    J[1,2] = 0
    J[2,0] = 0
    J[2,1] = -h * (gamma + delta)
    J[2,2] = 1 + h * delta
    return J

def newton(CAn,CTn,CSn,tol = 1e-8,max_iter = 1000):
    X0 = np.array([
        CAn + h * dCA(CAn, CTn, CSn),
        CTn + h * dCT(CAn, CTn, CSn),
        CSn + h * dCS(CAn, CTn, CSn)
    ])
    Xn = X0
    iter = 0
    for iter in range(max_iter):
        J = Jacobian(Xn[0],Xn[1],Xn[2],h)
        J_inv = np.linalg.inv(J)
        Xn1 = Xn - np.dot(J_inv, F(CAn, CTn, CSn,Xn[0],Xn[1],Xn[2])) #itération de newton à chaque pas de temps   xn+1 = xn - J^-1 * F(xn)
        if (np.linalg.norm(Xn-Xn1)<tol):
            return Xn1
        Xn = Xn1
    print("Newton ne converge pas")
    return Xn1

def euler_implicite():
    CA_tab = np.zeros(N+1)
    CT_tab = np.zeros(N+1)
    CS_tab = np.zeros(N+1)
    CA_tab[0] = 1/3
    CT_tab[0] = 1/3
    CS_tab[0] = 1/3
    for i in range(N):
        CA_tab[i+1] , CT_tab[i+1] , CS_tab[i+1] = newton(CA_tab[i],CT_tab[i],CS_tab[i])
    return CA_tab , CT_tab , CS_tab

def euler_explicite():
    CA_tab = np.zeros(N+1)
    CT_tab = np.zeros(N+1)
    CS_tab = np.zeros(N+1)
    CA_tab[0] = 1/3
    CT_tab[0] = 1/3
    CS_tab[0] = 1/3
    for i in range(N):
        CA_tab[i+1] = CA_tab[i] + h * dCA(CA_tab[i],CT_tab[i],CS_tab[i])
        CT_tab[i+1] = CT_tab[i] + h * dCT(CA_tab[i],CT_tab[i],CS_tab[i])
        CS_tab[i+1] = CS_tab[i] + h * dCS(CA_tab[i],CT_tab[i],CS_tab[i])
        """if(CA_tab[i+1] < 0 or CT_tab[i+1] < 0 or CS_tab[i+1] < 0):
            CA_tab[i+1] = CA_tab[i]
            CT_tab[i+1] = CT_tab[i]
            CS_tab[i+1] = CS_tab[i]
        """

    return CA_tab , CT_tab , CS_tab

def f(y):  #Système des EDO
    return np.array([dCA(y[0],y[1],y[2]),dCT(y[0],y[1],y[2]),dCS(y[0],y[1],y[2])])

def runge_kutta():  #yn+1 = 1/6 * k1 + 2/6 * k2 + 2/6 * k3 + 1/6 * k4
    y = np.zeros((N+1,3))
    y[0,0] = 1/3
    y[0,1] = 1/3
    y[0,2] = 1/3
    for i in range(N):
        k1 = f(y[i])
        k2 = f(y[i]+ h * k1/2)
        k3 = f(y[i]+ h * k2/2)
        k4 = f(y[i]+ h * k3)
        y[i+1] = y[i] + (k1/6 + k2/3 + k3/3 + k4/6) * h
    return y

#adams-Bashforth yn+1* = yn + h/2 * (3*f(yn) - f(yn-1))
#adams-Moulton yn+1 = yn + h/2 * (f(yn+1*) + f(yn))
def predicteur_correcteur():  #adams-Bashforth 2nd ordre prédicteur , adams-Moulton 2nd ordre correcteur
    y = np.zeros((N+1,3))
    y[0,0] = 1/3
    y[0,1] = 1/3
    y[0,2] = 1/3
    y[1] = runge_kutta()[1]  #on utilise la méthode de Runge-Kutta pour le premier pas
    for i in range(1,N):
        y_pred = y[i] + h/2 * (3 * f(y[i]) - f(y[i-1]))  #prédicteur
        f_pred= f(y_pred)
        y[i+1] = y[i] + (f_pred + f(y[i])) * h/2   #correcteur
    return y

#intialisation
alpha = 0.1  # productivité photosynthétique
beta = 0.5   # perte par respiration
gamma = 0.2  # passage vers le sol
delta = 0.1  # perte du sol vers l'atmosphère
k = 1.0       # biomasse max
h = 1.0       # pas de temps
T = 200
N = int(T/h)
t = np.linspace(0, T, N+1)


CA_tab , CT_tab , CS_tab = euler_explicite()

plt.figure(figsize=(13,9))
plt.subplot(2,2,1)
plt.plot(t, CA_tab, label='CA')
plt.plot(t, CT_tab, label='CT')
plt.plot(t, CS_tab, label='CS')
plt.xlabel('Temps')
plt.ylabel('Concentration')
plt.title('Concentration en fonction du temps (Explicite)')
plt.grid()
plt.legend()


CA_tab , CT_tab , CS_tab = euler_implicite()

plt.subplot(2,2,2)
plt.plot(t, CA_tab, label='CA')
plt.plot(t, CT_tab, label='CT')
plt.plot(t, CS_tab, label='CS')
plt.xlabel('Temps')
plt.ylabel('Concentration')
plt.title('Concentration en fonction du temps (Implicite)')
plt.grid()
plt.legend()


y = runge_kutta()

plt.subplot(2,2,3)
plt.plot(t, y[:,0], label='CA')
plt.plot(t, y[:,1], label='CT')
plt.plot(t, y[:,2], label='CS')
plt.xlabel('Temps')
plt.ylabel('Concentration')
plt.title('Concentration en fonction du temps (Runge-Kutta4)')
plt.grid()
plt.legend()


y = predicteur_correcteur()

plt.subplot(2,2,4)
plt.plot(t, y[:,0], label='CA')
plt.plot(t, y[:,1], label='CT')
plt.plot(t, y[:,2], label='CS')
plt.xlabel('Temps')
plt.ylabel('Concentration')
plt.title('Concentration en fonction du temps (Prédicteur-Correcteur)')
plt.grid()
plt.legend()

plt.show()

"""
for i in range (1,20):
    gamma = gamma+1/200
    y = runge_kutta()
    plt.plot(t, y[:,0], label='CA pour gamma = '"{:.3f}".format(gamma))
total = y[:,0] + y[:,1] + y[:,2]
plt.plot(t, total, '--',label="Carbone total")
plt.xlabel('Temps')
plt.ylabel('Concentration')
plt.title('Concentration en fonction du temps (Runge-Kutta4), alpha = 0.16,β = 0.13,γ=δ = 0.1 ')
plt.grid()
plt.legend()

plt.show()
"""
"""
for i in range (1,20):
    gamma = gamma+1/200
    y = runge_kutta()
    plt.plot(t, y[:,2], label='CS pour gamma = '"{:.3f}".format(gamma))
total = y[:,0] + y[:,1] + y[:,2]
plt.plot(t, total, '--',label="Carbone total")
plt.xlabel('Temps')
plt.ylabel('Concentration')
plt.title('Concentration en fonction du temps (Runge-Kutta4), alpha = 0.16,β = 0.13,γ=δ = 0.1 ')
plt.grid()
plt.legend()

plt.show()
"""
"""
for i in range (1,20):
    gamma = gamma+1/200
    y = runge_kutta()
    plt.plot(t, y[:,1], label='CT pour gamma = '"{:.3f}".format(gamma))
total = y[:,0] + y[:,1] + y[:,2]
plt.plot(t, total, '--',label="Carbone total")
plt.xlabel('Temps')
plt.ylabel('Concentration')
plt.title('Concentration en fonction du temps (Runge-Kutta4), alpha = 0.16,β = 0.13,γ=δ = 0.1 ')
plt.grid()
plt.legend()

plt.show()
"""
"""
alpha = 0.10
for i in range (1,18):
    alpha = alpha+1/200
    print(alpha)
    y = runge_kutta()
    plt.plot(t, y[:,2], label='CS pour alpha = '"{:.3f}".format(alpha))
total = y[:,0] + y[:,1] + y[:,2]
plt.plot(t, total, '--',label="Carbone total")
plt.xlabel('Temps')
plt.ylabel('Concentration')
plt.title('Concentration en fonction du temps (Runge-Kutta4),β = 0.13,γ=δ = 0.01 ')
plt.grid()
plt.legend()

plt.show()

"""
"""
k = 0.25
alpha = 0.15
beta = 0.11
gamma = 0.01
delta = 0.01
for i in range (1,20):
    k = k+1/10
    print(k)
    y = runge_kutta()
    plt.plot(t, y[:,2], label='CS pour k = '"{:.3f}".format(k))
total = y[:,0] + y[:,1] + y[:,2]
plt.plot(t, total, '--',label="Carbone total")
plt.xlabel('Temps')
plt.ylabel('Concentration')
plt.title('Concentration en fonction du temps (Runge-Kutta4),alpha = 0.16,β = 0.11,gamma = 0.01 ')
plt.grid()
plt.legend()

plt.show()
"""


