import requests
from io import BytesIO
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import cv2

#url = "https://upload.wikimedia.org/wikipedia/commons/thumb/3/37/Minecraft_Key-art.png/640px-Minecraft_Key-art.png" #NIE ŁADUJE
url = "https://i.pinimg.com/236x/2e/7f/f4/2e7ff44a7f343c61b511b1b266ca26df.jpg" #ŁADUJE
response = requests.get(url)

if response.status_code != 200:
    plt.figure(figsize=(8, 8))
    plt.text(0.5, 0.5, "Nie udało się pobrać obrazu.\nStrona nie pozwala na zdalne ładowanie zdjęcia.",
             ha='center', va='center', fontsize=14)
    plt.show()
else:
    image = Image.open(BytesIO(response.content)).convert("RGB")

plt.figure(figsize=(8, 8))
plt.imshow(image)
plt.title("Pobrany obraz")
plt.show()

img_array = np.array(image)
colors = ('r', 'g', 'b')
plt.figure(figsize=(8, 8))
for i, col in enumerate(colors):
    hist = cv2.calcHist([img_array], [i], None, [256], [0, 256])
    plt.plot(hist, color=col)
plt.title("Histogram dla kanałów RGB")
plt.xlabel("Wartości pikseli")
plt.ylabel("Liczba pikseli")
plt.show()

gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
plt.figure(figsize=(8, 8))
plt.hist(gray.ravel(), bins=256, color='black')
plt.title("Histogram ogólny (jasność)")
plt.xlabel("Wartość jasności")
plt.ylabel("Liczba pikseli")
plt.show()

def evaluate_image_quality(gray_img):
    hist = cv2.calcHist([gray_img], [0], None, [256], [0, 256])
    hist_norm = hist / hist.sum()

    mean_intensity = np.mean(gray_img)
    contrast = gray_img.std()
    dynamic_range = np.max(gray_img) - np.min(gray_img)

    if contrast < 30:
        quality = "Zbyt mały kontrast"
    elif mean_intensity < 50:
        quality = "Zbyt ciemny obraz"
    elif mean_intensity > 200:
        quality = "Zbyt jasny obraz"
    else:
        quality = "Dobra jakość obrazu"

    print(f"Średnia jasność: {mean_intensity:.2f}")
    print(f"Kontrast: {contrast:.2f}")
    print(f"Zakres dynamiczny: {dynamic_range}")
    print("Ocena:", quality)
    return quality

quality = evaluate_image_quality(gray)

def enhance_image(gray_img, quality):
    enhanced = gray_img.copy()
    if "kontrast" in quality.lower():
        enhanced = cv2.equalizeHist(gray_img)
    elif "ciemny" in quality.lower():
        enhanced = cv2.convertScaleAbs(gray_img, alpha=1.2, beta=30)
    elif "jasny" in quality.lower():
        enhanced = cv2.convertScaleAbs(gray_img, alpha=0.8, beta=-30)
    return enhanced

if quality != "Dobra jakość obrazu":
    improved = enhance_image(gray, quality)
    plt.figure(figsize=(8, 8))
    plt.subplot(1, 2, 1)
    plt.imshow(gray, cmap='gray')
    plt.title("Oryginał (słaby)")
    plt.subplot(1, 2, 2)
    plt.imshow(improved, cmap='gray')
    plt.title("Po poprawie jakości")
    plt.show()
