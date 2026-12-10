import numpy as np
import control as ct
from matrices import A,B,C,E 

# Man made code

Q = np.diag([100,100,100,1,1,1])
R = np.diag([1,1,1])

K,P,poles = ct.lqr(A,B,Q,R)

print("LQR Gain K:")
print(K)

print("\nRiccati Solution P:")
print(P)

print("\nClosed-loop eigenvalues:")
print(poles)