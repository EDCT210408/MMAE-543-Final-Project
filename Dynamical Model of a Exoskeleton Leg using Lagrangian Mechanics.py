import sympy as sp
from sympy.physics.mechanics import dynamicsymbols

# Man Made Code

# Defining parameters that are always positive and do not vary with time
L1, L2, L3 = sp.symbols('L1 L2 L3', positive=True) 
m1, m2, m3 = sp.symbols('m1 m2 m3', positive=True)
I1, I2, I3 = sp.symbols('I1 I2 I3', positive=True)
g = sp.symbols('g', positive=True)
# We define Time
t=sp.symbols("t")

# Defining coordinates that change with time
theta_1, theta_2, theta_3 = dynamicsymbols('theta_1, theta_2, theta_3')
tau_1, tau_2, tau_3, tau_hum_1, tau_hum_2, tau_hum_3 = dynamicsymbols('tau_1,tau_2,tau_3,tau_hum_1,tau_hum_2,tau_hum_3')

# Defining the derivatives of the absolute angles (Velocity/Acceleration)
theta_1_dot = sp.diff(theta_1,t)
theta_2_dot = sp.diff(theta_2,t)
theta_3_dot = sp.diff(theta_3,t)

theta_1_ddot = sp.diff(theta_1,t,2)
theta_2_ddot = sp.diff(theta_2,t,2)
theta_3_ddot = sp.diff(theta_3,t,2)


# Now we define the kinetic energies of the individual links
T_1 = 1/2*m1*(L1/2*theta_1_dot)**2 + 1/2*I1*theta_1_dot**2

T_2 = 1/2*m2*(L1**2 * theta_1_dot**2 + 1/4*L2**2 *theta_2_dot**2 + L1*L2*theta_1_dot*theta_2_dot*sp.cos(theta_1-theta_2)) + 1/2*I2*theta_2_dot**2

T_3 = 1/2*m3*(L1**2 * theta_1_dot**2 +2*L1*L2*theta_1_dot*theta_2_dot*sp.cos(theta_1-theta_2) + L1*L3*theta_1_dot*theta_3_dot*sp.cos(theta_1 - theta_3) + L2**2 * theta_2_dot**2 + L2*L3*theta_2_dot*theta_3_dot*sp.cos(theta_2 - theta_3)+ 1/4*L3**2 * theta_3_dot**2) + 1/2*I3*theta_3_dot**2

# Now we define the potential energies of the individual links

U_1 = -m1*g*1/2*L1*sp.cos(theta_1)

U_2 = -m2*g*(L1*sp.cos(theta_1) + 1/2*L2*sp.cos(theta_2))

U_3 = -m3*g*(L1*sp.cos(theta_1)+L2*sp.cos(theta_2)+ 1/2*L3*sp.cos(theta_3))

# The Lagrangian is defined as well as torques 

L = (T_1 + T_2 + T_3) - (U_1 + U_2 + U_3)

Q1 = tau_1 - tau_2

Q2 = tau_2 - tau_3

Q3 = tau_3

H1 = tau_hum_1 - tau_hum_2

H2 = tau_hum_2 - tau_hum_3

H3 = tau_hum_3

theta_i = [theta_1, theta_2, theta_3]
theta_i_dot = [theta_1_dot, theta_2_dot, theta_3_dot]
Qi = [tau_1 - tau_2, tau_2 - tau_3, tau_3 ]
tau_hum_i=[tau_hum_1 - tau_hum_2, tau_hum_2 - tau_hum_3
,tau_hum_3 ]
results=[]

for i in range(3):
    L_theta_i_par = sp.diff(L,theta_i[i])
    L_theta_i_dot_par = sp.diff(L,theta_i_dot[i])
    f= L_theta_i_dot_par
    f_dot = sp.diff(f,t)
    EOM_i = f_dot - L_theta_i_par - Qi[i] - tau_hum_i[i]
    EOM_i = sp.expand(EOM_i)
    EOM_i = sp.simplify(EOM_i)
    EOM_i = sp.trigsimp(EOM_i)
    results.append(EOM_i)
    print("Equation of motion", i+1)
    sp.pprint(EOM_i)