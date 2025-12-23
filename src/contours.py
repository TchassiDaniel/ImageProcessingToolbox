from PIL import Image
import math
import os

class ContoursDetector:
    """
    Implémentation manuelle des algorithmes de détection de contours.
    Utilise PIL.Image pour la manipulation pixel par pixel.
    """

    @staticmethod
    def to_grayscale(image: Image) -> Image:
        """Convertit l'image en niveaux de gris."""
        return image.convert("L")

    @staticmethod
    def clamp(value, min_val=0, max_val=255):
        """Limite une valeur à l'intervalle [0, 255]."""
        return max(min_val, min(int(value), max_val))

    def apply_convolution(self, image: Image, kernel: list) -> list:
        """
        Applique une convolution sur une image en niveaux de gris.
        Retourne une liste de listes (float) pour conserver les valeurs hors [0, 255]
        avant le calcul de la norme du gradient.
        """
        width, height = image.size
        # On suppose un noyau carré (ex: 3x3)
        size_k = int(len(kernel)**0.5)
        offset = size_k // 2
        
        # Résultat intermédiaire en float pour la précision des calculs (Gx, Gy)
        output = [[0.0 for _ in range(height)] for _ in range(width)]

        for x in range(width):
            for y in range(height):
                acc = 0.0
                for u in range(size_k):
                    for v in range(size_k):
                        img_x = x + u - offset
                        img_y = y + v - offset

                        if 0 <= img_x < width and 0 <= img_y < height:
                            pixel = image.getpixel((img_x, img_y))
                            # Le noyau est une liste à plat
                            k_val = kernel[v * size_k + u]
                            acc += pixel * k_val
                output[x][y] = acc
        return output

    def fast_sobel(self, image: Image):
        """
        Filtre de Sobel.
        Calcule les gradients Gx, Gy, ainsi que la norme du gradient.
        """
        img_gray = self.to_grayscale(image)
        width, height = img_gray.size

        # Noyaux de Sobel
        gx_kernel = [-1, 0, 1, -2, 0, 2, -1, 0, 1]
        gy_kernel = [-1, -2, -1, 0, 0, 0, 1, 2, 1]

        gx = self.apply_convolution(img_gray, gx_kernel)
        gy = self.apply_convolution(img_gray, gy_kernel)

        norm_img = Image.new("L", (width, height))
        
        for x in range(width):
            for y in range(height):
                # Norme du gradient: |G| = sqrt(Gx[x][y]**2 + gy[x][y]**2)
                val = math.sqrt(gx[x][y]**2 + gy[x][y]**2)
                norm_img.putpixel((x, y), self.clamp(val))
        
        return norm_img

    def apply_roberts(self, image: Image) -> Image:
        """Filtre de Roberts (masques 2x2)."""
        img_gray = self.to_grayscale(image)
        width, height = img_gray.size
        
        # Noyaux de Roberts
        gx_k = [1, 0, 0, -1]
        gy_k = [0, 1, -1, 0]
        
        gx = self.apply_convolution(img_gray, gx_k)
        gy = self.apply_convolution(img_gray, gy_k)
        
        res = Image.new("L", (width, height))
        for x in range(width):
            for y in range(height):
                val = math.sqrt(gx[x][y]**2 + gy[x][y]**2)
                res.putpixel((x, y), self.clamp(val))
        return res

    def apply_laplacian(self, image: Image) -> Image:
        """Filtre Laplacien (dérivée seconde)."""
        img_gray = self.to_grayscale(image)
        width, height = img_gray.size
        
        # Noyau symétrique pour une approximation sur 8 voisins
        kernel = [1, 1, 1, 1, -8, 1, 1, 1, 1]
        
        lap = self.apply_convolution(img_gray, kernel)
        
        res = Image.new("L", (width, height))
        for x in range(width):
            for y in range(height):
                # On prend la valeur absolue pour visualiser les passages par zéro
                res.putpixel((x, y), self.clamp(abs(lap[x][y])))
        return res

    def hough_transform(self, edge_image: Image, threshold=100):
        """
        Approche globale : Transformée de Hough pour la détection de droites.
        Construit l'espace accumulateur (rho, theta) à partir d'une image de contours.
        """
        width, height = edge_image.size
        # La longueur maximale de rho est la diagonale de l'image
        diag_len = int(math.sqrt(width**2 + height**2))
        
        # Accumulateur : Theta (0 à 180°) x Rho (-diag à +diag)
        # On utilise un dictionnaire pour économiser de la mémoire en Python pur
        accumulator = {} 

        for x in range(width):
            for y in range(height):
                pixel = edge_image.getpixel((x, y))
                if pixel > threshold:  # On ne traite que les pixels de contour (après seuillage)
                    for theta_deg in range(0, 180):
                        theta = math.radians(theta_deg)
                        # Formule de passage en coordonnées polaires : rho = x*cos(theta) + y*sin(theta)
                        rho = int(x * math.cos(theta) + y * math.sin(theta))
                        
                        key = (theta_deg, rho)
                        accumulator[key] = accumulator.get(key, 0) + 1
        
        # Création d'une image de l'espace de Hough (pour visualisation)
        hough_img = Image.new("L", (180, diag_len * 2))
        if accumulator:
            max_vote = max(accumulator.values())
            for (t, r), count in accumulator.items():
                val = int((count / max_vote) * 255)
                # On centre rho verticalement
                hough_img.putpixel((t, r + diag_len), val)
        
        return hough_img

if __name__ == "__main__":
    try:
        results_dir = "../results/contours"
        os.makedirs(results_dir, exist_ok=True)

        # Charger l'image
        original = Image.open("image.png")
        detector = ContoursDetector()

        print("Calcul de Sobel...")
        sobel_img = detector.fast_sobel(original)
        sobel_img.save(os.path.join(results_dir, "result_sobel.png"))

        print("Calcul du Laplacien...")
        laplacian_img = detector.apply_laplacian(original)
        laplacian_img.save(os.path.join(results_dir, "result_laplacian.png"))

        print("Calcul de l'espace de Hough (cela peut être long)...")
        hough_space = detector.hough_transform(sobel_img, threshold=120)
        hough_space.save(os.path.join(results_dir, "result_hough.png"))

        print(f"Terminé ! Toutes les images ont été sauvegardées dans {results_dir}.")

    except FileNotFoundError:
        print("Erreur : image.png non trouvée.")