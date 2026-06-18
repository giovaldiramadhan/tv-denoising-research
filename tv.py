import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable

def rof_tv_denoise(f, 
                   lam=0.1, 
                   dt=0.125, 
                   tol=1e-5, 
                   max_iter=1000):
    # dt = min(dt, 0.9 / (1.0 + 4.0 * lam))
    m, n = f.shape
    U = f.copy().astype(np.float64)
    print(f"\nλ = {lam}")
    print(f"{'Iteration':>10} {'Error':>15}")
    for k in range(max_iter):
        U_old = U.copy()
        Ux = np.roll(U, -1, axis=1) - U
        Uy = np.roll(U, -1, axis=0) - U
        norm = np.sqrt(Ux**2 + Uy**2 + 1e-8)
        Px = Ux / norm
        Py = Uy / norm
        divP = (
            (Px - np.roll(Px, 1, axis=1)) +
            (Py - np.roll(Py, 1, axis=0))
        )
        U = U - dt * (U - f - lam * divP)
        err = np.linalg.norm(U - U_old) / (m * n)
        print(f"{k+1:>10} {err:>15.6e}")
        if err < tol:
            break
    return np.clip(U, 0, 1)

def psnr(a, b):
    mse = np.mean(
        (a.astype(np.float64) - b.astype(np.float64)) ** 2
    )
    if mse == 0:
        return float('inf')
    return 10.0 * np.log10(1.0 / mse)

clean_filename = 'synthesized_image.png'
noisy_filename = 'noisyimage.png'

clean_img = Image.open(clean_filename).convert('L')
noisy_img = Image.open(noisy_filename).convert('L')

clean = np.array(clean_img).astype(np.float64) / 255.0
noisy = np.array(noisy_img).astype(np.float64) / 255.0

print(f"\nPSNR noisy image = {psnr(clean, noisy):.2f} dB")

lambda_list = [0.1, 0.3, 0.5, 0.7]
results = []

for lam in lambda_list:
    U = rof_tv_denoise(
        noisy,
        lam=lam,
        dt=0.125,
        tol=1e-5,
        max_iter=1000
    )
    current_psnr = psnr(clean, U)
    print(f"PSNR denoised λ={lam} : {current_psnr:.2f} dB")
    results.append((lam, U, current_psnr))

best_lam = 0.1
best_U = None
best_psnr = None

for lam, U, current_psnr in results:
    if lam == best_lam:
        best_U = U
        best_psnr = current_psnr

diff = np.abs(clean - best_U)
fig, axes = plt.subplots(3, 3, figsize=(15, 13))

axes[0,0].imshow(clean, cmap='gray', vmin=0, vmax=1)
axes[0,0].set_title("Clean Image")
axes[0,0].axis('off')

axes[0,1].imshow(noisy, cmap='gray', vmin=0, vmax=1)
axes[0,1].set_title(f"Noisy Image\nPSNR = {psnr(clean, noisy):.2f} dB")
axes[0,1].axis('off')
axes[0,2].axis('off')

for i, (lam, U, current_psnr) in enumerate(results):
    row = 1
    col = i % 3
    if i >= 3:
        row = 2
    axes[row, col].imshow(
        U,
        cmap='gray',
        vmin=0,
        vmax=1
    )
    axes[row, col].set_title(
        f"Denoised λ={lam}\nPSNR = {current_psnr:.2f} dB"
    )
    axes[row, col].axis('off')

im = axes[2,1].imshow(
    diff,
    cmap='gray',
    vmin=0,
    vmax=0.2
)
axes[2,1].set_title(
    f"Difference Image\n|Clean - Denoised λ={best_lam}|"
)
axes[2,1].axis('off')

divider = make_axes_locatable(axes[2,1]) 
cax = divider.append_axes("bottom", size="5%", pad=0.05) 
cbar = fig.colorbar(im, cax=cax, orientation='horizontal')
cbar.set_ticks([0, 0.1, 0.2])

axes[2,2].axis('off')
plt.tight_layout()
plt.savefig(
    'tv_difference_result.png',
    dpi=150,
    bbox_inches='tight',
    facecolor='white'
)