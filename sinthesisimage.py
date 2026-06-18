import numpy as np
import matplotlib.pyplot as plt

H, W = 256, 256
img = np.zeros((H, W), dtype=np.float32)
def draw_rect(img, x, y, w, h, value):
    img[y:y+h, x:x+w] = value
draw_rect(img, 20, 20, 25, 65, 0.55) #coordinate system,
draw_rect(img, 50, 50, 95, 55, 0.88)
draw_rect(img, 30, 35, 40, 35, 0.72)
draw_rect(img, 20, 127, 80, 45, 0.65)
draw_rect(img, 200, 50, 35, 120, 0.5)
draw_rect(img, 215, 190, 30, 40, 0.6)
draw_rect(img, 112, 138, 95, 68, 0.9)
plt.figure(figsize=(6,6))
plt.imshow(img, cmap='gray', vmin=0, vmax=1) #1 = white, 0 = black
plt.axis('off')
plt.savefig('synthesized_image.png',bbox_inches='tight',pad_inches=0)
plt.show()