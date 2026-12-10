import numpy as np
import control as ct
from matrices import A,B,C,E 

# We do pole placement 
obs_poles = [-20,-15,-17, -25,-15,-30]

H = ct.place(A.T, C.T, obs_poles).T 

A_obs = A - H@C

# %%
eigenvalues_obs = np.linalg.eigvals(A_obs)


print("Observer Gain H:")
print(H)

print("\nObserver Eigenvalues:")
print(eigenvalues_obs)

print("\nObserver Gain Dimensions:")
print(H.shape)