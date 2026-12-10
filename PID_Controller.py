import numpy as np
import control as ct
import sympy as sp
from scipy.integrate import solve_ivp
from matrices import A,B,C,E 

# Man made code

Ki = np.diag([2,2,2])
Kp = np.diag([10,10, 10])
Kd = np.diag([5, 5, 1])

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
plt.title('PID - Absolute Angular Position Response')
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import trapezoid

# Extract states
theta = sol.y[:3, :]
omega = sol.y[3:6, :]
z = sol.y[6:9, :]

# Relative joint positions and velocities
q = T @ theta
q_dot = T @ omega

# Errors for zero reference
e = -q
e_dot = -q_dot

# Actuator torques
U = Kp @ e + Ki @ z + Kd @ e_dot

# Total control effort
J_u = trapezoid(np.sum(U**2, axis=0), sol.t)

print("PID Total Control Effort:", J_u)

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
plt.title('PID - Actuator Torque Response')
plt.legend()
plt.grid()
plt.tight_layout()
plt.savefig("PID_Control_Effort.png", dpi=300)
plt.show()



