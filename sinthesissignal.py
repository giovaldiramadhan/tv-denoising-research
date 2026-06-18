import numpy as np
import matplotlib.pyplot as plt

N = 256
x_true = np.zeros(N)
x_true[0:48] = 1.5
x_true[48:88] = 6.0
x_true[88:165] = 0.5
x_true[165:180] = 4.8
x_true[180:205] = 0.0
x_true[205:] = 3.0
sigma = 0.5
noise = sigma * np.random.randn(N)
y = x_true + noise
rmse_noisy = np.sqrt(np.mean((y - x_true) ** 2))
print("Noisy RMSE =", rmse_noisy)
np.save("original_signal.npy", x_true)
np.save("noisy_signal.npy", y)
plt.figure(figsize=(10,4))
plt.plot(x_true,color='blue',linewidth=2,label='Original Signal')
plt.plot(y,color='red',linewidth=1,label='Noisy Signal')
plt.title(f'Original & Noisy Signal (RMSE={rmse_noisy:.5f})')
plt.legend()
plt.grid(True)
plt.show()