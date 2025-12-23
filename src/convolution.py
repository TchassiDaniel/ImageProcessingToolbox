from PIL import Image
import math
import os

class SpatialFiltering:
    """
    Implémentation des filtres de traitement spatial.
    - Filtres passe-bas (Moyenneur, Gaussien)
    - Filtres non-linéaires (Médian, Min, Max)
    """

    @staticmethod
    def to_grayscale(image: Image) -> Image:
        """Convertit l'image en nuances de gris."""
        return image.convert("L")

    @staticmethod
    def clamp(value, min_val=0, max_val=255):
        """Limite une valeur à l'intervalle [0, 255]."""
        return max(min_val, min(int(value), max_val))

    def apply_convolution(self, image: Image, kernel: list, divisor: float = None) -> Image:
        """
        Applique une convolution 2D générique.
        Gère la normalisation.
        """
        img_gray = self.to_grayscale(image)
        width, height = img_gray.size
        size_k = int(len(kernel)**0.5)
        offset = size_k // 2
        
        # Calcul du diviseur si non fourni (somme des coefficients)
        if divisor is None:
            divisor = sum(kernel)
            if divisor == 0: divisor = 1

        res_img = Image.new("L", (width, height))

        for x in range(width):
            for y in range(height):
                acc = 0.0
                for u in range(size_k):
                    for v in range(size_k):
                        # Gestion des bords par effet miroir
                        img_x = x + u - offset
                        img_y = y + v - offset
                        
                        if img_x < 0: img_x = abs(img_x)
                        if img_y < 0: img_y = abs(img_y)
                        if img_x >= width: img_x = 2 * width - img_x - 1
                        if img_y >= height: img_y = 2 * height - img_y - 1

                        pixel = img_gray.getpixel((img_x, img_y))
                        acc += pixel * kernel[v * size_k + u]
                
                final_val = int(acc / divisor)
                res_img.putpixel((x, y), self.clamp(final_val))
        
        return res_img

    def mean_filter(self, image: Image, size: int = 3) -> Image:
        """Filtre moyenneur."""
        # Création d'un noyau rempli de 1 (coefficients égaux)
        kernel = [1] * (size * size)
        return self.apply_convolution(image, kernel)

    def gaussian_filter_5x5(self, image: Image) -> Image:
        """Filtre Gaussien 5x5 spécifique."""
        kernel = [
            1, 2, 3, 2, 1,
            2, 6, 8, 6, 2,
            3, 8, 10, 8, 3,
            2, 6, 8, 6, 2,
            1, 2, 3, 2, 1
        ]
        return self.apply_convolution(image, kernel, divisor=98)

    def rank_filter(self, image: Image, size: int = 3, mode: str = "median") -> Image:
        """
        Filtres non-linéaires basés sur le rang.
        - median : Filtre médian
        - min : Filtre minimum (Erosion)
        - max : Filtre maximum (Dilatation)
        """
        img_gray = self.to_grayscale(image)
        width, height = img_gray.size
        offset = size // 2
        res_img = Image.new("L", (width, height))

        for x in range(width):
            for y in range(height):
                neighborhood = []
                for u in range(size):
                    for v in range(size):
                        img_x = x + u - offset
                        img_y = y + v - offset
                        
                        if 0 <= img_x < width and 0 <= img_y < height:
                            neighborhood.append(img_gray.getpixel((img_x, img_y)))
                
                # Tri des valeurs du voisinage
                neighborhood.sort()
                
                if mode == "median":
                    val = neighborhood[len(neighborhood) // 2]
                elif mode == "min":
                    val = neighborhood[0]
                elif mode == "max":
                    val = neighborhood[-1]
                
                res_img.putpixel((x, y), val)
        
        return res_img

if __name__ == "__main__":
    try:
        results_dir = "../results/convolution"
        os.makedirs(results_dir, exist_ok=True)

        # 1. Chargement de l'image originale
        img = Image.open("image.png")
        filt = SpatialFiltering()

        print("Traitement en cours...")

        # 2. Application du Filtre Moyenneur (3x3 et 7x7)
        print("- Filtre Moyenneur...")
        mean3 = filt.mean_filter(img, size=3)
        mean3.save(os.path.join(results_dir, "spatial_moyenne_3x3.png"))
        
        mean7 = filt.mean_filter(img, size=7)
        mean7.save(os.path.join(results_dir, "spatial_moyenne_7x7.png"))

        # 3. Application du Filtre Gaussien (5x5)
        print("- Filtre Gaussien...")
        gauss = filt.gaussian_filter_5x5(img)
        gauss.save(os.path.join(results_dir, "spatial_gaussien_5x5.png"))

        # 4. Application du Filtre Médian (Nettoyage Poivre et Sel)
        print("- Filtre Médian...")
        median = filt.rank_filter(img, size=3, mode="median")
        median.save(os.path.join(results_dir, "spatial_median_3x3.png"))

        # 5. Filtres Min et Max
        print("- Filtres Min et Max...")
        min_v8 = filt.rank_filter(img, size=3, mode="min")
        min_v8.save(os.path.join(results_dir, "spatial_min_v8.png"))
        
        max_v8 = filt.rank_filter(img, size=3, mode="max")
        max_v8.save(os.path.join(results_dir, "spatial_max_v8.png"))

        print(f"Terminé ! Toutes les images ont été enregistrées dans {results_dir}.")

    except FileNotFoundError:
        print("Erreur : image.png introuvable.")