from PIL import Image
import math
import os

class HistogramProcessor:
    """
    Implémentation des traitements basés sur l'histogramme et les opérations 
    ponctuelles/arithmétiques.
    """

    @staticmethod
    def to_grayscale(image: Image) -> Image:
        """Conversion en nuances de gris (L)."""
        return image.convert("L")

    @staticmethod
    def clamp(val):
        return max(0, min(255, int(val)))

    def linear_stretching(self, image: Image) -> Image:
        """Transformation linéaire / Étirement de contraste."""
        img = self.to_grayscale(image)
        width, height = img.size
        mini, maxi = img.getextrema()
        
        # Optimisation par table de correspondance (LUT)
        lut = []
        for i in range(256):
            if maxi == mini:
                lut.append(i)
            else:
                # Formule : I' = 255 * (I - min) / (max - min)
                lut.append(self.clamp(255 * (i - mini) / (maxi - mini)))
        
        return img.point(lut)

    def stretching_saturation(self, image: Image, s_min: int, s_max: int) -> Image:
        """Transformation linéaire avec saturation."""
        img = self.to_grayscale(image)
        
        lut = []
        for i in range(256):
            if i <= s_min:
                lut.append(0)
            elif i >= s_max:
                lut.append(255)
            else:
                # Formule de la transformation linéaire avec saturation
                val = 255 * (i - s_min) / (s_max - s_min)
                lut.append(self.clamp(val))
        
        return img.point(lut)

    def gamma_correction(self, image: Image, gamma: float) -> Image:
        """Transformation non-linéaire : Correction Gamma."""
        img = self.to_grayscale(image)
        
        lut = []
        for i in range(256):
            # Formule : n' = n^(1/gamma) 
            # Note: normalisation à [0,1] pour le calcul de la puissance
            norm_val = i / 255.0
            gamma_val = math.pow(norm_val, 1/gamma)
            lut.append(self.clamp(gamma_val * 255))
            
        return img.point(lut)

    def histogram_equalization(self, image: Image) -> Image:
        """Égalisation globale de l'histogramme."""
        img = self.to_grayscale(image)
        width, height = img.size
        nb_pixels = width * height
        
        # Etape 1 : Calcul de l'histogramme
        hist = img.histogram()
        
        # Etape 2 & 3 : Probabilité cumulée (Densité de probabilité normalisée)
        cdf = [0] * 256
        acc = 0
        for i in range(256):
            acc += hist[i]
            cdf[i] = acc / nb_pixels
            
        # Etape 4 : Transformation
        lut = [self.clamp(cdf[i] * 255) for i in range(256)]
        
        return img.point(lut)

    def arithmetic_add(self, img1: Image, img2: Image) -> Image:
        """Addition d'images."""
        # On s'assure que les deux images ont la même taille et sont en gris
        i1 = self.to_grayscale(img1)
        i2 = self.to_grayscale(img2).resize(i1.size)
        
        res = Image.new("L", i1.size)
        for x in range(i1.width):
            for y in range(i1.height):
                # R(x,y) = Min( f(x,y)+g(x,y) ; 255 )
                val = i1.getpixel((x,y)) + i2.getpixel((x,y))
                res.putpixel((x,y), self.clamp(val))
        return res

    def arithmetic_sub(self, img1: Image, img2: Image) -> Image:
        """Soustraction d'images."""
        i1 = self.to_grayscale(img1)
        i2 = self.to_grayscale(img2).resize(i1.size)
        
        res = Image.new("L", i1.size)
        for x in range(i1.width):
            for y in range(i1.height):
                # S(x,y) = Max( f(x,y)-g(x,y) ; 0 )
                val = i1.getpixel((x,y)) - i2.getpixel((x,y))
                res.putpixel((x,y), self.clamp(val))
        return res

    def logic_op(self, img1: Image, img2: Image, op="AND") -> Image:
        """Opérations logiques ET / OU."""
        i1 = self.to_grayscale(img1)
        i2 = self.to_grayscale(img2).resize(i1.size)
        
        if op == "AND":
            return Image.eval(i1, lambda p: p) # On pourrait utiliser ImageChops
        # Version manuelle pour l'exemple
        res = Image.new("L", i1.size)
        for x in range(i1.width):
            for y in range(i1.height):
                p1, p2 = i1.getpixel((x,y)), i2.getpixel((x,y))
                val = (p1 & p2) if op == "AND" else (p1 | p2)
                res.putpixel((x,y), val)
        return res

    def interpolation_nearest(self, image: Image, factor: float) -> Image:
        """Interpolation du plus proche voisin."""
        img = self.to_grayscale(image)
        w, h = img.size
        new_w, new_h = int(w * factor), int(h * factor)
        res = Image.new("L", (new_w, new_h))
        
        for x in range(new_w):
            for y in range(new_h):
                # On va chercher le pixel source le plus proche (copie)
                src_x = min(int(x / factor), w - 1)
                src_y = min(int(y / factor), h - 1)
                res.putpixel((x,y), img.getpixel((src_x, src_y)))
        return res

if __name__ == "__main__":
    try:
        results_dir = "../results/contraste"
        os.makedirs(results_dir, exist_ok=True)
        
        proc = HistogramProcessor()
        original = Image.open("image.png")
        
        print("1. Étirement linéaire...")
        linear = proc.linear_stretching(original)
        linear.save(os.path.join(results_dir, "hist_stretching.png"))

        print("2. Saturation (Smin=50, Smax=200)...")
        sat = proc.stretching_saturation(original, 50, 200)
        sat.save(os.path.join(results_dir, "hist_saturation.png"))

        print("3. Correction Gamma (1.5)...")
        gamma = proc.gamma_correction(original, 1.5)
        gamma.save(os.path.join(results_dir, "hist_gamma.png"))

        print("4. Égalisation d'histogramme...")
        equalized = proc.histogram_equalization(original)
        equalized.save(os.path.join(results_dir, "hist_equalized.png"))

        print("5. Addition d'images (Image + Image)...")
        added = proc.arithmetic_add(original, original)
        added.save(os.path.join(results_dir, "hist_addition.png"))

        print("6. Interpolation Proche Voisin (Zoom x2)...")
        zoomed = proc.interpolation_nearest(original, 2.0)
        zoomed.save(os.path.join(results_dir, "hist_zoom_nn.png"))

        print(f"Terminé ! Toutes les images ont été sauvegardées dans {results_dir}.")

    except Exception as e:
        print(f"Erreur : {e}")