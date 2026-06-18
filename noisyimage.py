from PIL import Image
import numpy as np

filename = 'synthesized_image.png'
I = Image.open(filename).convert('L')
I_array = np.array(I) # each pixel intensity becomes a matrix element,
sigma = 10
noise = np.random.normal(0, sigma, I_array.shape)
I_array_noise = I_array + noise
I_array_noise = np.clip(I_array_noise, 0, 255).astype(np.uint8)
J = Image.fromarray(I_array_noise)
output_filename = 'noisyimage.png'
J.save(output_filename)
mse = np.mean((I_array.astype(np.float64) - I_array_noise.astype(np.float64)) ** 2)
psnr = 10 * np.log10((255 ** 2) / mse) #maximum pixel value from a image
print("PSNR =", psnr)