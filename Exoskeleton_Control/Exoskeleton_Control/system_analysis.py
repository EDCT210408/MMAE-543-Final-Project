"""Open-loop system analysis. AI-assisted coding (ChatGPT)."""
import numpy as np
from matrices import A,B,C,E

def main():
    n = A.shape[0]
    eigenvalues = np.linalg.eigvals(A)
    print('Open-loop eigenvalues:', eigenvalues)
    M_c = np.hstack([np.linalg.matrix_power(A,i) @ B for i in range(n)])
    rank_c = np.linalg.matrix_rank(M_c)
    print('\nControllability matrix:\n', M_c)
    print('Dimensions:', M_c.shape, 'Rank:', rank_c)
    if rank_c == n:
        print('Fully controllable; therefore stabilizable.')
    else:
        print('Not fully controllable; further stabilizability testing required.')
    N_o = np.vstack([C @ np.linalg.matrix_power(A,i) for i in range(n)])
    rank_o = np.linalg.matrix_rank(N_o)
    print('\nObservability matrix:\n', N_o)
    print('Dimensions:', N_o.shape, 'Rank:', rank_o)
    if rank_o == n:
        print('Fully observable; therefore detectable.')
    else:
        print('Not fully observable; further detectability testing required.')

if __name__ == '__main__': main()
