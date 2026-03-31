import cv2
import numpy as np

img = cv2.imread("image.jpg", cv2.IMREAD_COLOR)
n = 8 # Níveis de cinza por canal
levels = np.linspace(0, 255, n, endpoint=True).astype(np.uint8)

# Método
def quantizar_uniforme(img, n):
    bins = 250 //n
    q = (img // bins) * bins + bins//2
    return q.astype(np.uint8)

quant = quantizar_uniforme(img, n)
cv2.imwrite("halflife_quant_unif.jpg", quant)

# Quantizar com o K-means
z = img.reshape((-1,3)).astype(np.float32)

k = 16 # Número de cores na paleta
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
_, labels, centers = cv2.kmeans(z, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
centers = np.uint8(centers)
quant = centers[labels.flatten()].reshape(img.shape)
cv2.imwrite("image_quant_kmeans16.jpg", quant)

# Amostragem
height, width =img.shape[:2]
# Downsample
down = cv2.resize(img, (width//2, height//2), interpolation = cv2.INTER_AREA)
cv2.imwrite("image-down_2x.jpg", down)

# Upsample
up = cv2.resize(img, (width*2, height*2), interpolation = cv2.INTER_NEAREST)
cv2.imwrite("image_up_2x.jpg", up)
