from PIL import Image
import math
import random
import os

class SegmentationToolbox:
    """
    Implémentation des algorithmes de segmentation.
    Approche pixel par pixel avec PIL.
    """

    @staticmethod
    def to_grayscale(image: Image) -> Image:
        return image.convert("L")

    # 1. Méthodes par seuillage

    def global_threshold(self, image: Image, T: int) -> Image:
        """Seuillage simple (ou global) à deux classes."""
        img_gray = self.to_grayscale(image)
        width, height = img_gray.size
        res = Image.new("L", (width, height))

        for x in range(width):
            for y in range(height):
                val = img_gray.getpixel((x, y))
                res.putpixel((x, y), 255 if val >= T else 0)
        return res

    def otsu_threshold(self, image: Image) -> int:
        """Algorithme de Otsu pour la détermination automatique du seuil."""
        img_gray = self.to_grayscale(image)
        width, height = img_gray.size
        total_pixels = width * height
        
        # Calcul de l'histogramme
        hist = img_gray.histogram()

        best_thresh = 0
        min_intra_class_var = float('inf')

        # On teste toutes les valeurs de seuil possibles T
        for t in range(1, 255):
            # Classe 1 (0 à t-1)
            p1 = sum(hist[:t]) / total_pixels
            if p1 == 0: continue
            mu1 = sum(i * hist[i] for i in range(t)) / (p1 * total_pixels)
            var1 = sum(((i - mu1)**2) * hist[i] for i in range(t)) / (p1 * total_pixels)

            # Classe 2 (t à 255)
            p2 = 1.0 - p1
            if p2 == 0: break
            mu2 = sum(i * hist[i] for i in range(t, 256)) / (p2 * total_pixels)
            var2 = sum(((i - mu2)**2) * hist[i] for i in range(t, 256)) / (p2 * total_pixels)

            # Calcul de la variance intra-classe pondérée
            intra_var = p1 * var1 + p2 * var2

            if intra_var < min_intra_class_var:
                min_intra_class_var = intra_var
                best_thresh = t
        
        return best_thresh

    def adaptive_threshold(self, image: Image, block_size: int = 16) -> Image:
        """Seuillage local adaptatif basé sur la moyenne du voisinage."""
        img_gray = self.to_grayscale(image)
        width, height = img_gray.size
        res = Image.new("L", (width, height))

        for x in range(0, width, block_size):
            for y in range(0, height, block_size):
                # Définir la fenêtre du bloc
                box = (x, y, min(x + block_size, width), min(y + block_size, height))
                region = img_gray.crop(box)
                
                # Calcul de la moyenne locale pour servir de seuil
                pixels = list(region.getdata())
                avg = sum(pixels) / len(pixels)
                
                # Appliquer le seuil sur le bloc
                for bx in range(box[0], box[2]):
                    for by in range(box[1], box[3]):
                        val = img_gray.getpixel((bx, by))
                        res.putpixel((bx, by), 255 if val >= avg else 0)
        return res

    # 2. Méthode des K-Moyennes (K-Means)

    def k_means(self, image: Image, k: int = 3, max_iter: int = 10) -> Image:
        """Algorithme des k-moyennes appliqué à l'intensité des pixels."""
        img_gray = self.to_grayscale(image)
        width, height = img_gray.size
        pixels = list(img_gray.getdata())

        # 1. Initialisation aléatoire des centres de clusters
        centers = random.sample(range(256), k)
        
        for _ in range(max_iter):
            clusters = [[] for _ in range(k)]
            # 2. Affectation de chaque pixel au cluster le plus proche
            for p in pixels:
                distances = [abs(p - c) for c in centers]
                closest = distances.index(min(distances))
                clusters[closest].append(p)
            
            # 3. Recalcul des centres comme moyenne des pixels du cluster
            new_centers = []
            for i in range(k):
                if clusters[i]:
                    new_centers.append(sum(clusters[i]) // len(clusters[i]))
                else:
                    new_centers.append(random.randint(0, 255))
            
            if new_centers == centers: break
            centers = new_centers

        # Création de l'image segmentée
        res = Image.new("L", (width, height))
        for i, p in enumerate(pixels):
            distances = [abs(p - c) for c in centers]
            val = centers[distances.index(min(distances))]
            res.putpixel((i % width, i // width), val)
        return res

    # 3. Méthode par croissance de régions

    def region_growing(self, image: Image, seed: tuple, tolerance: int = 10) -> Image:
        """Segmentation par croissance de régions à partir d'un germe initial."""
        img_gray = self.to_grayscale(image)
        width, height = img_gray.size
        res = Image.new("L", (width, height), 0)
        
        target_val = img_gray.getpixel(seed)
        visited = set()
        queue = [seed]
        visited.add(seed)

        while queue:
            curr_x, curr_y = queue.pop(0)
            res.putpixel((curr_x, curr_y), 255)

            # Examiner les 4-voisins
            for dx, dy in [(-1,0), (1,0), (0,-1), (0,1)]:
                nx, ny = curr_x + dx, curr_y + dy
                if 0 <= nx < width and 0 <= ny < height and (nx, ny) not in visited:
                    val = img_gray.getpixel((nx, ny))
                    # Critère d'homogénéité : la différence avec la valeur du germe
                    if abs(val - target_val) <= tolerance:
                        visited.add((nx, ny))
                        queue.append((nx, ny))
        return res

if __name__ == "__main__":
    try:
        results_dir = "../results/segmentation"
        os.makedirs(results_dir, exist_ok=True)

        img = Image.open("image.png")
        seg = SegmentationToolbox()

        print("Calcul du seuil optimal via Otsu...")
        t_otsu = seg.otsu_threshold(img)
        img_otsu = seg.global_threshold(img, t_otsu)
        img_otsu.save(os.path.join(results_dir, "seg_otsu.png"))

        print("Segmentation par K-moyennes (k=4)...")
        img_km = seg.k_means(img, k=4)
        img_km.save(os.path.join(results_dir, "seg_kmeans.png"))

        print("Seuillage adaptatif...")
        img_adapt = seg.adaptive_threshold(img)
        img_adapt.save(os.path.join(results_dir, "seg_adaptatif.png"))

        # Exemple Region Growing (germe au centre approximatif)
        w, h = img.size
        print(f"Croissance de région à partir de ({w//2}, {h//2})...")
        img_grow = seg.region_growing(img, (w//2, h//2), tolerance=15)
        img_grow.save(os.path.join(results_dir, "seg_region_growing.png"))

        print(f"Terminé ! Toutes les images ont été sauvegardées dans {results_dir}.")

    except Exception as e:
        print(f"Erreur : {e}")