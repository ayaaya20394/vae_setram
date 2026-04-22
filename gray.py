import cv2
import os

def grayscale_folder(input_folder, output_folder):
    """
    Convertit en gris + Normalisation 256x256
    Garde 100% de la frame (pas de suppression de début/fin)
    """
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # Liste tous les fichiers dans le dossier
    files = sorted(os.listdir(input_folder))  # tri pour garder l'ordre

    for i, filename in enumerate(files):
        file_path = os.path.join(input_folder, filename)
        img = cv2.imread(file_path)

        if img is None:
            continue  # ignore fichiers non-images

        # 1. Convertir en niveau de gris
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # 2. AJOUT : Normalisation 256x256 (écrase l'image sans rien supprimer)
        # On utilise INTER_AREA pour garder la netteté du rail
        final = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA)

        # Sauvegarder dans le dossier de sortie
        output_path = os.path.join(output_folder, filename)
        cv2.imwrite(output_path, final)

        if i % 10 == 0:
            print(f"{i+1}/{len(files)} images traitées")

    print(f"Conversion et Normalisation terminées ! Dossier : {output_folder}")

# Exemple d'utilisation
input_folder = "A"  
output_folder = "B"  

grayscale_folder(input_folder, output_folder)