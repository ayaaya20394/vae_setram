import cv2
import numpy as np
import os

def get_roi_perspective(input_folder, output_folder):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    for filename in os.listdir(input_folder):
        img = cv2.imread(os.path.join(input_folder, filename))
        if img is None: continue
        
        h, w = img.shape[:2]

        # --- DÉFINITION DU TRAPÈZE (Cible le métal uniquement) ---
        # On définit les 4 coins du rail sur la photo brute
        src_pts = np.float32([
            [w * 0.485, h * 0.35], # Haut Gauche
            [w * 0.555, h * 0.35], # Haut Droite
            [w * 0.740, h * 1.0],  # Bas Droite
            [w * 0.410, h * 1.0]   # Bas Gauche
        ])

        # --- DÉFINITION DE LA SORTIE (Rectangle droit) ---
        # On demande à OpenCV de redresser le trapèze en un rectangle
        dst_pts = np.float32([
            [0, 0], 
            [256, 0], 
            [256, 512], 
            [0, 512]
        ])

        # Calcul de la transformation
        matrix = cv2.getPerspectiveTransform(src_pts, dst_pts)
        
        # Génération de la ROI parfaite
        roi_rectifiee = cv2.warpPerspective(img, matrix, (256, 512))

        # Sauvegarde
        cv2.imwrite(os.path.join(output_folder, f"roi_{filename}"), roi_rectifiee)

    print("Extraction ROI terminée !")

# Utilisation
get_roi_perspective("mes_frames", "resultat_roi_pro")