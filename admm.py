import numpy as np
import scipy.sparse
import scipy.sparse.linalg

def tv_admm_boyd(b, lam, rho, alpha=1.0):
    MAX_ITER = 1000
    ABSTOL   = 1e-4
    RELTOL   = 1e-2
    
    n = len(b)
    b = b.reshape(-1, 1)    
    e = np.ones(n)
    D = scipy.sparse.spdiags([e, -e], [0, 1], n, n).tocsc()
    DtD = D.T @ D
    I = scipy.sparse.eye(n, format='csc')
    A = I + rho * DtD
    
    x = np.zeros((n, 1))
    z = np.zeros((n, 1))
    u = np.zeros((n, 1))
    
    for k in range(MAX_ITER):
        x = scipy.sparse.linalg.spsolve(A, b + rho * D.T @ (z - u)).reshape(-1, 1)        
        z_old = z.copy()
        Ax_hat = alpha * D @ x + (1 - alpha) * z_old
        z = shrinkage(Ax_hat + u, lam / rho)
        
        u = u + Ax_hat - z
        
        r_norm  = np.linalg.norm(D @ x - z)
        s_norm  = np.linalg.norm(-rho * D.T @ (z - z_old))
        eps_pri  = np.sqrt(n) * ABSTOL + RELTOL * max(np.linalg.norm(D @ x), np.linalg.norm(-z))
        eps_dual = np.sqrt(n) * ABSTOL + RELTOL * np.linalg.norm(rho * D.T @ u)
        
        if r_norm < eps_pri and s_norm < eps_dual:
            break
    
    return x.flatten()

def shrinkage(a, kappa):
    return np.maximum(0, a - kappa) - np.maximum(0, -a - kappa)