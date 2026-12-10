"""Nonlinear model and symbolic linearization. AI-assisted coding (ChatGPT)."""
import sympy as sp
import numpy as np
from pathlib import Path

x1,x2,x3,x4,x5,x6 = sp.symbols('x1 x2 x3 x4 x5 x6', real=True)
tau1,tau2,tau3 = sp.symbols('tau1 tau2 tau3', real=True)
tau_hum1,tau_hum2,tau_hum3 = sp.symbols('tau_hum1 tau_hum2 tau_hum3', real=True)
X = sp.Matrix([x1,x2,x3,x4,x5,x6])
U_act = sp.Matrix([tau1,tau2,tau3])
U_hum = sp.Matrix([tau_hum1,tau_hum2,tau_hum3])
L1,L2,L3 = map(sp.Rational, ['0.38','0.40','0.20'])
m1,m2,m3 = map(sp.Rational, ['9.0','4.0','1.0'])
I1,I2,I3 = map(sp.Rational, ['0.126','0.057','0.00369'])
g = sp.Rational('9.81')

M11 = I1 + L1**2*(m1/4+m2+m3)
M22 = I2 + L2**2*(m2/4+m3)
M33 = I3 + m3*L3**2/4
M12 = L1*L2*(m2/2+m3)*sp.cos(x1-x2)
M13 = m3*L1*L3/2*sp.cos(x1-x3)
M23 = m3*L2*L3/2*sp.cos(x2-x3)
M = sp.Matrix([[M11,M12,M13],[M12,M22,M23],[M13,M23,M33]])
D12 = L1*L2*(m2/2+m3)*sp.sin(x1-x2)
D13 = m3*L1*L3/2*sp.sin(x1-x3)
D23 = m3*L2*L3/2*sp.sin(x2-x3)
D = sp.Matrix([[0,D12,D13],[-D12,0,D23],[-D13,-D23,0]])
Vs = sp.Matrix([x4**2,x5**2,x6**2])
G = sp.Matrix([g*L1*(m1/2+m2+m3)*sp.sin(x1),g*L2*(m2/2+m3)*sp.sin(x2),m3*g*L3/2*sp.sin(x3)])
B_tau = sp.Matrix([[1,-1,0],[0,1,-1],[0,0,1]])
Bh = B_tau.copy()
RHS = B_tau*U_act + Bh*U_hum - D*Vs - G
Y = sp.Matrix([x1,x2,x3])
x_eq = dict.fromkeys(X,0)
eq_subs = {**x_eq,tau1:-tau_hum1,tau2:-tau_hum2,tau3:-tau_hum3}

def linearize():
    # Differentiate M*a = RHS implicitly; equivalent to differentiating M.LUsolve(RHS).
    # At equilibrium a = 0, so the derivative-of-M term vanishes.
    M_eq = M.subs(x_eq)
    A_bottom = M_eq.LUsolve(RHS.jacobian(X).subs(eq_subs))
    A_eq = sp.zeros(3,3).row_join(sp.eye(3)).col_join(A_bottom)
    B_eq = sp.zeros(3,3).col_join(M_eq.LUsolve(RHS.jacobian(U_act).subs(eq_subs)))
    E_eq = sp.zeros(3,3).col_join(M_eq.LUsolve(RHS.jacobian(U_hum).subs(eq_subs)))
    C_eq = Y.jacobian(X).subs(eq_subs)
    return A_eq,B_eq,C_eq,E_eq

def main():
    M_eq = M.subs(x_eq)
    RHS_eq = RHS.subs(x_eq)
    for name,mat in [('Equilibrium mass matrix',M_eq),('Equilibrium centrifugal matrix',D.subs(x_eq)),('Equilibrium gravity vector',G.subs(x_eq)),('State derivative at zero state (before torque balance)',sp.zeros(3,1).col_join(M_eq.LUsolve(RHS_eq)))]:
        print('\n'+name+':'); sp.pprint(mat.evalf(6))
    equations = [sp.Eq(v,0) for v in RHS_eq]
    print('\nEquilibrium equations:')
    for eq in equations: sp.pprint(eq)
    print('\nEquilibrium torque relationships:')
    for sol in sp.solve(equations,list(U_act),dict=True):
        for var,expr in sol.items(): sp.pprint(sp.Eq(var,expr))
    matrices = dict(zip(('A','B','C','E'),linearize()))
    for name,mat in matrices.items():
        print(f'\n{name}_eq: {mat.shape}'); sp.pprint(mat.evalf(5))
    path = Path(__file__).with_name('state_space.npz')
    np.savez(path, **{k:np.array(v,dtype=float) for k,v in matrices.items()})
    print(f'\nSaved {path}')

if __name__ == '__main__': main()
