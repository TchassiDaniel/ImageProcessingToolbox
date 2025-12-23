import os
import sys
import time
import base64
from io import BytesIO
from datetime import datetime
from PIL import Image

try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.progress import Progress, SpinnerColumn, TextColumn
    from rich.prompt import Prompt, Confirm
    from rich.style import Style
except ImportError:
    print("Erreur: La bibliothèque 'rich' n'est pas installée.")
    print("Veuillez l'installer en utilisant: pip install -r requirements.txt")
    sys.exit(1)

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

try:
    from constraste import HistogramProcessor
    from convolution import SpatialFiltering
    from contours import ContoursDetector
    from segmentation import SegmentationToolbox
    from transforme_fourrier import FourierProcessor
except ImportError as e:
    print(f"Erreur d'importation : {e}")
    print("Assurez-vous que le dossier 'src' est présent et contient les scripts nécessaires.")
    sys.exit(1)

# Configuration Rich
console = Console()
MENU_STYLE = Style(color="cyan")
PROMPT_STYLE = Style(color="magenta", bold=True)
INFO_STYLE = Style(color="green")
ERROR_STYLE = Style(color="red", bold=True)
PARAM_STYLE = Style(color="yellow")

# Définition des Globales
ALGORITHMS = {
    "Contraste": {
        "Étirement linéaire": ("linear_stretching", {}),
        "Saturation": ("stretching_saturation", {"s_min": 50, "s_max": 200}),
        "Correction Gamma": ("gamma_correction", {"gamma": 1.5}),
        "Égalisation d'histogramme": ("histogram_equalization", {}),
        "Addition (auto)": ("arithmetic_add", {"img2_name": "image.png"}),
        "Interpolation Voisin": ("interpolation_nearest", {"factor": 2.0}),
    },
    "Convolution": {
        "Filtre Moyenneur": ("mean_filter", {"size": 3}),
        "Filtre Gaussien (5x5)": ("gaussian_filter_5x5", {}),
        "Filtre Médian": ("rank_filter", {"size": 3, "mode": "median"}),
        "Filtre Minimum (Érosion)": ("rank_filter", {"size": 3, "mode": "min"}),
        "Filtre Maximum (Dilatation)": ("rank_filter", {"size": 3, "mode": "max"}),
    },
    "Contours": {
        "Filtre de Sobel": ("fast_sobel", {}),
        "Filtre de Roberts": ("apply_roberts", {}),
        "Filtre Laplacien": ("apply_laplacian", {}),
        "Transformée de Hough": ("hough_transform", {"threshold": 120}),
    },
    "Segmentation": {
        "Seuillage Global (Otsu)": ("otsu_threshold", {}),
        "Seuillage Adaptatif": ("adaptive_threshold", {"block_size": 16}),
        "K-Moyennes": ("k_means", {"k": 4}),
        "Croissance de Région": ("region_growing", {"seed": "center", "tolerance": 15}),
    },
    "Fourier": {
        "Visualisation du Spectre": ("get_spectrum_viz", {}),
        "Passe-Bas (Flou)": ("apply_filter", {"radius": 30, "filter_type": 'low_pass'}),
        "Passe-Haut (Détails)": ("apply_filter", {"radius": 30, "filter_type": 'high_pass'}),
        "Rehaussement de contraste": ("contrast_enhancement", {"radius": 20, "strength": 1.5})
    }
}
PROCESSORS = {
    "Contraste": (HistogramProcessor, "contraste"),
    "Convolution": (SpatialFiltering, "convolution"),
    "Contours": (ContoursDetector, "contours"),
    "Segmentation": (SegmentationToolbox, "segmentation"),
    "Fourier": (FourierProcessor, "fourier"),
}


# Fonction Essentielles

def display_help():
    """Prints the help message inside a Rich Panel."""
    help_text = (
        "[bold]Ce script vous permet d'appliquer différents algorithmes de traitement d'images.[/bold]\n\n"
        "[bold cyan]Instructions:[/bold cyan]\n"
        "1. Choisissez une image (chemin personnalisé ou l'image par défaut).\n"
        "2. Naviguez dans les menus en entrant le [u]numéro[/u] de l'option désirée.\n"
        "3. Lors du choix d'un algorithme unique, vous pourrez [bold]personnaliser ses paramètres[/bold].\n"
        "4. Après une exécution groupée, un rapport HTML peut être généré.\n"
        "5. À chaque étape, tapez [bold]'r'[/bold] pour revenir ou [bold]'q'[/bold] pour quitter."
    )
    console.print(Panel(help_text, title="[bold green]Aide du Programme[/bold green]", border_style="green", expand=False))

def get_custom_parameters(params):
    """Interactively prompts the user to set custom values for algorithm parameters."""
    custom_params = params.copy()
    if not custom_params:
        return custom_params

    console.print("\nConfiguration des paramètres : (laissez vide pour utiliser la valeur par défaut)", style=PROMPT_STYLE)
    
    # Filter out special, non-tunable parameters
    tunable_params = {k: v for k, v in custom_params.items() if k not in ["img2_name", "seed", "mode"]}

    for key, default_value in tunable_params.items():
        param_type = type(default_value)
        while True:
            try:
                user_input = Prompt.ask(f"- Entrez une valeur pour '[param_style]{key}[/param_style]' ({param_type.__name__})", default=str(default_value))
                if user_input == str(default_value):
                    custom_params[key] = default_value
                    break
                # Cast to the correct type
                custom_params[key] = param_type(user_input)
                break
            except (ValueError, TypeError):
                console.print(f"Entrée invalide. Veuillez entrer une valeur de type '{param_type.__name__}'.", style=ERROR_STYLE)
    
    return custom_params

def select_image():
    default_image = os.path.join('src', 'image.png')
    while True:
        console.print("\nSélection de l'image :", style=PROMPT_STYLE)
        path = Prompt.ask(f"Entrez le chemin, ou laissez vide pour le défaut ([cyan]'{default_image}'[/cyan])", default=default_image, show_default=False)
        if os.path.exists(path):
            console.print(f"Image '[cyan]{path}[/cyan]' sélectionnée.", style=INFO_STYLE)
            return path
        else:
            console.print(f"Erreur : Le fichier '{path}' n'a pas été trouvé.", style=ERROR_STYLE)

def image_to_base64(image_path):
    try:
        with open(image_path, "rb") as img_file:
            return base64.b64encode(img_file.read()).decode('utf-8')
    except Exception: return ""

def generate_html_report(original_image_path, results_data):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_filename = f"report_{timestamp}.html"
    original_base64 = image_to_base64(original_image_path)
    html_content = f"""<!DOCTYPE html><html lang="fr"><head><meta charset="UTF-8"><title>Rapport</title><style>body{{font-family:sans-serif;margin:2em;background-color:#f4f4f9;}}h1,h2{{color:#333;}}.container{{display:flex;flex-wrap:wrap;gap:2em;}}.card{{background:#fff;border-radius:8px;box-shadow:0 4px 8px rgba(0,0,0,0.1);padding:1em;text-align:center;width:300px;}}.card img{{max-width:100%;border-radius:4px;}}.card h3{{margin:0.5em 0;color:#555;}}</style></head><body><h1>Rapport de Traitement</h1><p>Généré le: {timestamp.replace('_',' à ')}</p><h2>Image Originale</h2><div class="card"><img src="data:image/png;base64,{original_base64}" alt="Originale"><h3>Original</h3></div><h2>Résultats</h2><div class="container">"""
    for result in results_data:
        b64_img = image_to_base64(result['path'])
        html_content += f"""<div class="card"><img src="data:image/png;base64,{b64_img}" alt="{result['algo_name']}"><h3>{result['algo_name']}</h3><small>({result['category']})</small></div>"""
    html_content += """</div></body></html>"""
    with open(report_filename, "w", encoding="utf-8") as f: f.write(html_content)
    console.print(f"\n[bold green]Rapport HTML généré ![/bold green] Fichier : '[cyan]{os.path.abspath(report_filename)}[/cyan]'")

def execute_algorithm(category, algo_name, image_path, progress=None, task_id=None, show_result=False, interactive=False):
    """Executes a single algorithm and returns its output path and name."""
    try:
        original_image = Image.open(image_path)
        processor_class, output_folder_name = PROCESSORS[category]
        processor_instance = processor_class()
        
        output_dir = os.path.join('results', output_folder_name)
        os.makedirs(output_dir, exist_ok=True)
        
        algo_method_name, params = ALGORITHMS[category][algo_name]
        
        if interactive:
            params = get_custom_parameters(params)
        else:
            params = params.copy()

        result_image = None
        
        if algo_method_name == "hough_transform":
            edge_image = ContoursDetector().fast_sobel(original_image)
            result_image = processor_instance.hough_transform(edge_image, **params)
        elif algo_method_name == "get_spectrum_viz":
            f_shift = processor_instance.forward_fft(original_image)
            result_image = processor_instance.get_spectrum_viz(f_shift)
        elif algo_method_name == "otsu_threshold":
            t_otsu = processor_instance.otsu_threshold(original_image)
            result_image = processor_instance.global_threshold(original_image, t_otsu)
        elif params.get("seed") == "center":
            w, h = original_image.size
            params["seed"] = (w // 2, h // 2)
            method = getattr(processor_instance, algo_method_name)
            result_image = method(original_image, **params)
        elif "img2_name" in params:
            img2_path = os.path.join('src', params.pop("img2_name"))
            img2 = Image.open(img2_path)
            method = getattr(processor_instance, algo_method_name)
            result_image = method(original_image, img2, **params)
        else:
            method = getattr(processor_instance, algo_method_name)
            result_image = method(original_image, **params)
        
        # Sauvegarde du résultat
        param_str = "_".join([f"{k}_{v}" for k, v in params.items() if k not in ['img2_name', 'seed', 'mode']])
        base_filename = algo_name.lower().replace(' ', '_').replace('(', '').replace(')', '').replace(':', '')
        output_filename = f"{base_filename}_{param_str}.png" if param_str else f"{base_filename}.png"
        output_path = os.path.join(output_dir, output_filename)
        
        result_image.save(output_path)
        
        if not progress:
            console.print(f"-> Résultat sauvegardé dans : '[cyan]{output_path}[/cyan]'", style=INFO_STYLE)

        if show_result and Confirm.ask("\nVoulez-vous afficher l'image résultante ?", default=True):
            result_image.show()
        
        return {"category": category, "algo_name": algo_name, "path": output_path}

    except Exception as e:
        console.print(f"Une erreur est survenue lors de l'exécution de '{algo_name}': {e}", style=ERROR_STYLE)
        return None
    finally:
        if progress:
            progress.update(task_id, advance=1)
            time.sleep(0.1)

def run_tasks_with_progress(tasks, image_path, description):
    results_data = []
    with Progress(SpinnerColumn(),TextColumn("[progress.description]{task.description}"),*Progress.get_default_columns(),TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),console=console) as progress:
        task_id = progress.add_task(description, total=len(tasks))
        for category, algo_name in tasks:
            progress.update(task_id, description=f"Traitement: [bold magenta]{algo_name}[/bold magenta]")
            result = execute_algorithm(category, algo_name, image_path, progress=progress, task_id=task_id)
            if result: results_data.append(result)
        progress.update(task_id, description="[bold green]Terminé ![/bold green]")
    console.print(f"\n[bold green]Toutes les opérations pour '{description}' sont terminées.[/bold green]")
    if results_data and Confirm.ask("\nVoulez-vous générer un rapport HTML avec les résultats ?", default=True):
        generate_html_report(image_path, results_data)

def category_menu(category_name, image_path):
    """Displays and handles the category-specific menu."""
    while True:
        console.print(Panel(f"Menu: {category_name}", style=MENU_STYLE, expand=False))
        algo_list = list(ALGORITHMS[category_name].keys())
        console.print("1) Appliquer [bold]tous[/bold] les algorithmes de cette catégorie")
        for i, name in enumerate(algo_list, 2):
            console.print(f"{i}) {name}")
        
        choice = Prompt.ask("\nVotre choix", choices=['r', 'q'] + [str(i) for i in range(1, len(algo_list) + 2)], default='r')

        if choice == 'q':
            if Confirm.ask("Êtes-vous sûr de vouloir quitter ?", default=False):
                console.print("Programme terminé.", style="bold yellow")
                sys.exit(0)
            continue
        if choice == 'r': return

        choice_num = int(choice)
        if choice_num == 1:
            tasks = [(category_name, name) for name in algo_list]
            run_tasks_with_progress(tasks, image_path, f"Catégorie: {category_name}")
        else:
            algo_name = algo_list[choice_num - 2]
            console.print(f"\nExécution de '[bold]{algo_name}[/bold]'...", style=INFO_STYLE)
            # Call with interactive=True for single runs
            execute_algorithm(category_name, algo_name, image_path, show_result=True, interactive=True)

def main_menu(image_path):
    while True:
        console.print(Panel("Menu Principal", style=MENU_STYLE, expand=False))
        console.print("1) Appliquer [bold red]TOUS[/bold red] les algorithmes sur l'image")
        category_list = list(PROCESSORS.keys())
        for i, name in enumerate(category_list, 2):
            console.print(f"{i}) Choisir la catégorie : [bold]{name}[/bold]")
        choice = Prompt.ask("\nVotre choix", choices=['r', 'q'] + [str(i) for i in range(1, len(category_list) + 2)], default='r')
        if choice == 'q':
            if Confirm.ask("Êtes-vous sûr de vouloir quitter ?", default=False):
                console.print("Programme terminé.", style="bold yellow")
                sys.exit(0)
            continue
        if choice == 'r': return
        choice_num = int(choice)
        if choice_num == 1:
            tasks = []
            for cat, algos in ALGORITHMS.items():
                for algo_name in algos: tasks.append((cat, algo_name))
            run_tasks_with_progress(tasks, image_path, "Traitement complet")
        else:
            category_name = category_list[choice_num - 2]
            category_menu(category_name, image_path)

def main():
    console.clear()
    display_help()
    while True:
        try:
            image_to_process = select_image()
            main_menu(image_to_process)
        except (KeyboardInterrupt):
            console.print("\n[bold yellow]Programme interrompu. Au revoir ![/bold yellow]")
            sys.exit(0)

if __name__ == "__main__":
    main()