import numpy as np
import control as ct
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from matrices import A,B,C,E 

# Man made code

H = np.array([
    [ 3.50000000e+01,  2.84719061e-14,  1.36520665e-14],
    [ 8.17082096e-14,  4.35000000e+01, -3.50000000e+00],
    [-6.36649821e-14, -3.50000000e+00,  4.35000000e+01],
    [ 2.41937904e+02,  2.55955089e+01, -1.76774046e+00],
    [ 7.69998227e+01,  3.63301247e+02, -5.41367131e+01],
    [-6.38154308e+01,  9.28594426e+01,  3.36703262e+02]
])

K = np.array([
    [1.38385462, -0.54542792, -0.07229349, 2.40674920, 0.83048189, 0.07556915],
    [0.23834365,  4.07487229, -0.18392064, 0.24893317, 1.65813764, 0.13631300],
    [0.11048625,  0.02619290,  9.09004761, 0.05445688, 0.09539997, 1.09159837]
])

def dynamics (t,X):
    
    x = X[:6]
    
    x_hat = X[6:12]
    
    tau_hum = [0,0,0]
    
    y = C@x
   
    u = -K@x_hat
    
    x_dot_hat = A@x_hat + B@u + H@( y-C @x_hat)
    
    x_dot = A@x + B@u + E@tau_hum
    
    return np.concatenate([x_dot, x_dot_hat])
    
    
x0= [0.1, -0.05 ,0.3 ,0, 0,0]

x_hat_0 = np.zeros(6)

X0 = np.concatenate([x0,x_hat_0])

sol = solve_ivp(dynamics, (0,10), X0)

# Coded by ChatGPT

theta = sol.y[:3, :]
tolerance = 0.005

for i in range(3):

    outside = np.where(np.abs(theta[i]) > tolerance)[0]

    if len(outside) == 0:
        settling_time = 0

    elif outside[-1] == len(sol.t) - 1:
        settling_time = np.inf

    else:
        settling_time = sol.t[outside[-1] + 1]

    print(f"Theta {i+1} settling time: {settling_time:.3f} s")

from scipy.integrate import trapezoid

theta = sol.y[:3, :]
error = -theta

ISE = trapezoid(np.sum(error**2, axis=0), sol.t)

print("Total ISE:", ISE)

import matplotlib.pyplot as plt

plt.figure(figsize=(10, 5))

plt.plot(sol.t, sol.y[0], label='Theta 1')
plt.plot(sol.t, sol.y[1], label='Theta 2')
plt.plot(sol.t, sol.y[2], label='Theta 3')

plt.axhline(0, color='black', linestyle='--',
            label='Reference')

plt.xlabel('Time (s)')
plt.ylabel('Angular Position (rad)')
plt.title('LQR with State Observer - Angular Position Response')
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import trapezoid

# Extract estimated states
x_hat = sol.y[6:12, :]

# Actuator torques
U = -K @ x_hat

# Total control effort
J_u = trapezoid(np.sum(U**2, axis=0), sol.t)

print("LQR Total Control Effort:", J_u)

# Individual actuator control efforts
for i in range(3):
    effort = trapezoid(U[i]**2, sol.t)
    print(f"Actuator {i+1} Control Effort: {effort:.6f}")

# Plot actuator torques
plt.figure(figsize=(10, 5))

plt.plot(sol.t, U[0], label='Torque 1')
plt.plot(sol.t, U[1], label='Torque 2')
plt.plot(sol.t, U[2], label='Torque 3')

plt.xlabel('Time (s)')
plt.ylabel('Actuator Torque (Nm)')
plt.title('LQR - Actuator Torque Response')
plt.legend()
plt.grid()
plt.tight_layout()
plt.savefig("LQR_Control_Effort.png", dpi=300)
plt.show()