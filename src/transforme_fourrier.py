from PIL import Image
import numpy as np
import math
import os

class FourierProcessor:
    """
    Implémentation des concepts de traitement dans le domaine fréquentiel.
    Utilise NumPy pour la FFT et PIL pour la gestion d'image.
    """

    @staticmethod
    def to_grayscale(image: Image) -> Image:
        return image.convert("L")

    def forward_fft(self, image: Image):
        """
        Calcule la transformée de Fourier et centre la composante continue (DC).
        """
        img_gray = self.to_grayscale(image)
        # Conversion en array numpy pour le calcul
        data = np.array(img_gray, dtype=float)
        
        # FFT 2D
        f_transform = np.fft.fft2(data)
        
        # Décalage des quadrants pour centrer la fréquence zéro
        f_shift = np.fft.fftshift(f_transform)
        
        return f_shift

    def inverse_fft(self, f_shift) -> Image:
        """
        Calcule la transformée de Fourier inverse.
        """
        # On remet les quadrants à leur place d'origine
        f_ishift = np.fft.ifftshift(f_shift)
        
        # FFT inverse
        img_back = np.fft.ifft2(f_ishift)
        
        # On ne garde que la partie réelle et on convertit en uint8
        img_back = np.abs(img_back)
        img_back = np.clip(img_back, 0, 255).astype(np.uint8)
        
        return Image.fromarray(img_back)

    def get_spectrum_viz(self, f_shift) -> Image:
        """
        Génère une image visible du spectre en utilisant une échelle logarithmique.
        Formule : log(1 + |F(u,v)|)
        """
        magnitude_spectrum = np.abs(f_shift)
        # Échelle logarithmique pour voir les hautes fréquences
        viz = 20 * np.log(1 + magnitude_spectrum)
        viz = np.clip(viz, 0, 255).astype(np.uint8)
        return Image.fromarray(viz)

    def create_circular_mask(self, shape, radius, type='low_pass'):
        """
        Crée un masque circulaire idéal pour le filtrage fréquentiel.
        - low_pass : Laisse passer les basses fréquences (centre).
        - high_pass : Laisse passer les hautes fréquences (périphérie).
        """
        rows, cols = shape
        crow, ccol = rows // 2 , cols // 2  # Centre
        
        mask = np.zeros((rows, cols), np.float32)
        
        # Calcul de la distance euclidienne pour chaque pixel par rapport au centre
        y, x = np.ogrid[:rows, :cols]
        mask_area = (x - ccol)**2 + (y - crow)**2 <= radius**2
        
        if type == 'low_pass':
            mask[mask_area] = 1
        else: # Cas passe-haut
            mask[:] = 1
            mask[mask_area] = 0
            
        return mask

    def apply_filter(self, image: Image, radius: int, filter_type='low_pass'):
        """
        Applique un filtre fréquentiel complet à une image.
        Le processus est : Image -> FFT -> Multiplication par Masque -> FFT Inverse -> Résultat
        """
        f_shift = self.forward_fft(image)
        
        # Création et application du masque par multiplication
        mask = self.create_circular_mask(f_shift.shape, radius, filter_type)
        filtered_f_shift = f_shift * mask
        
        return self.inverse_fft(filtered_f_shift)

    def contrast_enhancement(self, image: Image, radius: int, strength: float = 0.5):
        """
        Rehausse le contraste en utilisant un filtrage passe-haut.
        Formule : Image Originale + (Image Filtrée Passe-Haut * force)
        """
        img_gray = self.to_grayscale(image)
        original_data = np.array(img_gray, dtype=float)
        
        # Extraction des hautes fréquences
        high_pass_img = self.apply_filter(image, radius, 'high_pass')
        high_pass_data = np.array(high_pass_img, dtype=float)
        
        # On centre les hautes fréquences (moyenne à 0 pour l'addition)
        high_pass_data = high_pass_data - np.mean(high_pass_data)
        
        # Addition de la composante haute fréquence pour rehausser les détails
        enhanced_data = original_data + (strength * high_pass_data)
        enhanced_data = np.clip(enhanced_data, 0, 255).astype(np.uint8)
        
        return Image.fromarray(enhanced_data)

if __name__ == "__main__":
    try:
        results_dir = "../results/fourier"
        os.makedirs(results_dir, exist_ok=True)

        proc = FourierProcessor()
        img = Image.open("image.png")

        # 1. Visualisation du spectre
        f_data = proc.forward_fft(img)
        spectrum = proc.get_spectrum_viz(f_data)
        spectrum.save(os.path.join(results_dir, "result_spectrum.png"))
        print("Spectre sauvegardé.")

        # 2. Filtrage Passe-Bas (Flou / Lissage)
        # Un petit rayon = beaucoup de flou (peu d'infos conservées)
        low_pass = proc.apply_filter(img, radius=30, filter_type='low_pass')
        low_pass.save(os.path.join(results_dir, "result_low_pass.png"))
        print("Filtre Passe-Bas appliqué (Lissage).")

        # 3. Filtrage Passe-Haut (Contours / Détails)
        high_pass = proc.apply_filter(img, radius=30, filter_type='high_pass')
        high_pass.save(os.path.join(results_dir, "result_high_pass.png"))
        print("Filtre Passe-Haut appliqué (Contours).")

        # 4. Rehaussement de contraste
        enhanced = proc.contrast_enhancement(img, radius=20, strength=1.5)
        enhanced.save(os.path.join(results_dir, "result_enhanced.png"))
        print("Rehaussement de contraste terminé.")

        print(f"Terminé ! Toutes les images ont été sauvegardées dans {results_dir}.")

    except Exception as e:
        print(f"Erreur : {e}")