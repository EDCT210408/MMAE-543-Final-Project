import numpy as np
import control as ct
import sympy as sp
from scipy.integrate import solve_ivp
from matrices import A,B,C,E 

# Man made code

Ki = np.diag([1, 1, 1])
Kp = np.diag([1,0.5, 0.5])
Kd = np.diag([5, 2, 2])

 #changes absolute angles to relative angles for ease of use 
 
T = np.array([[1, 0, 0], [-1, 1, 0], [ 0, -1, 1]])

q_ref = np.zeros(3)

q_ref = [0,0,0]

q_ref_dot = [0,0,0]
    
def dynamics (t,X):
    
    x = X[:6]
    
    z = X[6:9]
    
    tau_hum = [0,0,0]
    
    q = T @ x[:3]
    
    q_dot = T @ x[3:]
    
    e = q_ref - q
    
    e_dot = q_ref_dot - q_dot
    
    u = Kp @e + Ki @ z + Kd @ e_dot
    
    z_dot = e
    
    x_dot = A@x + B@u + E@tau_hum
    
    return np.concatenate([x_dot, z_dot])
    
    
x0= [0.1, -0.05 ,0.3 ,0, 0,0]

z0 = np.zeros(3)

X0 = np.concatenate([x0,z0])

sol = solve_ivp(dynamics, (0,10), X0)

# Coded by ChatGPT

import matplotlib.pyplot as plt

plt.figure(figsize=(10, 5))

plt.plot(sol.t, sol.y[0], label='Theta 1')
plt.plot(sol.t, sol.y[1], label='Theta 2')
plt.plot(sol.t, sol.y[2], label='Theta 3')

plt.axhline(0, color='black', linestyle='--',
            label='Reference')

plt.xlabel('Time (s)')
plt.ylabel('Angular Position (rad)')
plt.title('PID - Absolute Angular Position Response')
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()





