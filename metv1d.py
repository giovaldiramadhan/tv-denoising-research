import numpy as np
import matplotlib.pyplot as plt
from tv1d import tv1d_denoise

x_true=np.load("original_signal.npy") 
y=np.load("noisy_signal.npy")

def rmse(x,y):
    return np.sqrt(np.mean((x-y)**2))
def soft_threshold(x,threshold): 
    return np.sign(x)*np.maximum(np.abs(x)-threshold,0.0) 
def S_alpha(x,alpha):
    v_star=soft_threshold(x,1.0/alpha)
    return (alpha/2.0)*(x-v_star)**2+np.abs(v_star) 
def M_alpha(x,alpha):
    return S_alpha(x,alpha)
def Phi_alpha(x,alpha):
    return np.abs(x)-M_alpha(x,alpha)
def D(x):
    return np.diff(x)
def METV_penalty(x,alpha): # TV penalty w/ METV regularization
    dx=D(x)
    return np.sum(Phi_alpha(dx,alpha)) 
def objective_function(x,y,lambda_reg,alpha):
    fidelity=0.5*np.sum((y-x)**2)
    regularizer=lambda_reg*METV_penalty(x,alpha)
    return fidelity+regularizer
def METV_1D(y,lambda_reg=1.0,alpha=0.35,max_iter=1000,tol=1e-6):
    if alpha>=1.0/lambda_reg: #obtain by analyzing second derivative of the objective function to ensure convexity
        raise ValueError(f"Convexity violated: alpha must be < {1/lambda_reg:.6f}")
    x_k=np.zeros_like(y)
    history=[] 
    objective_history=[] 
    for k in range(max_iter):
        l1_xk=tv1d_denoise(x_k,1.0/alpha) # compute v_k by applying TV denoising to x_k with lambda=1/alpha
        v_k=l1_xk # stored for next iteration
        z_k=y+lambda_reg*alpha*(x_k-v_k) # compute correction term z_k = y + lambda*alpha*(x_k - v_k)
        x_k_next=tv1d_denoise(z_k,lambda_reg) #compute the next iterate by solving the TV denoising problem
        diff=np.linalg.norm(x_k_next-x_k)/len(x_k) # convergence check
        history.append(diff)
        objective_history.append(objective_function(x_k_next,y,lambda_reg,alpha))
        x_k=x_k_next
        if diff<tol:
            break
    return x_k,history,objective_history

# explorasi beberapa paramter lambda dan alpha untuk menemukan hasil terbaik
lambda_values=np.arange(0.5,3.1,0.25)
results=[]
best_rmse=np.inf
best_lambda=None
best_alpha=None
best_signal=None
best_history=None
best_objective=None

for lambda_reg in lambda_values:
    alpha_max=1.0/lambda_reg
    alpha_values=np.arange(0.05,alpha_max,0.05)

    for alpha in alpha_values:
        try:
            x_est,history,obj_history=METV_1D(y,lambda_reg=lambda_reg,alpha=alpha)
            current_rmse=rmse(x_est,x_true)
            results.append((lambda_reg,alpha,current_rmse))

            if current_rmse<best_rmse:
                best_rmse=current_rmse
                best_lambda=lambda_reg
                best_alpha=alpha
                best_signal=x_est
                best_history=history
                best_objective=obj_history

        except Exception:
            pass

results=sorted(results,key=lambda x:x[2])

for i,(lam,alp,err) in enumerate(results[:10]):
    print(f"{i+1:2d} | lambda={lam:.3f} | alpha={alp:.3f} | RMSE={err:.6f}")

rmse_noisy=rmse(y,x_true)

print("\nBest Parameters")
print(f"Best lambda = {best_lambda:.4f}")
print(f"Best alpha  = {best_alpha:.4f}")
print(f"Best RMSE   = {best_rmse:.6f}")
print(f"Noisy RMSE  = {rmse_noisy:.6f}")

plt.figure(figsize=(12,4))
plt.plot(x_true,'b',linewidth=2,label='Original x')
plt.plot(y,'r',linewidth=1,label='Noisy y')
plt.plot(best_signal,'k',linewidth=2,label='Best METV')
plt.title(f"Best METV Result\nlambda={best_lambda:.3f}, alpha={best_alpha:.3f}, RMSE={best_rmse:.6f}")
plt.legend()
plt.grid(True)
plt.show()

plt.figure(figsize=(8,4))
plt.plot(best_history)
plt.title(f"Convergence History\nlambda={best_lambda:.3f}, alpha={best_alpha:.3f}")
plt.xlabel("Iteration")
plt.ylabel("Relative Change")
plt.grid(True)
plt.show()