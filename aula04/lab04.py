import cv2
import matplotlib.pyplot as plt

# carrega e exibe imagem
img = cv2.imread('image.jpg')
plt.imshow(img)
plt.title("imagem original")
plt.show()

# Histograma em escala cinza
img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
plt.subplot(121), plt.imshow(img_gray, cmap= 'gray'), plt.axis("off"), plt.title("Grayscale")
plt.subplot(122), plt.hist(img_gray.ravel(), 256, [0,256], color='k'), plt.title("Gray Histogram")
plt.show()

# Histograma colorido RGB
for i, c in enumerate(('r','g','b')):
    plt.plot(cv2.calcHist([img], [i], None, [256], [0, 256]), color = c)
plt.title('Histogram RGB'), plt.xlabel("Intensidade"), plt.ylabel("frequencia")
plt.show()



