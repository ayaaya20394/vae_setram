import torch
from torchvision import transforms
import os
import shutil
from PIL import Image
from skimage.metrics import structural_similarity as ssim
from train_vae import VAE 

# --- CONFIGURATION ---
TEST_DIR = "dataset/mixte"       
SOURCE_ORIGINALE = "mes_frames"  
MODEL_PATH = "vae_rail_setram.pth"
RESULT_DIR = "resultats_detection"
LATENT_DIM = 256
THRESHOLD = 0.15
DEVICE = torch.device("cpu")

# --- BASELINE DYNAMIQUE ---
# Valeur du MSE moyen observée sur tes rails normaux. 
MSE_BASELINE = 0.05 

def compute_score(img_t, recon_t):
    """
    Calcule le score hybride avec normalisation par Baseline.
    """
    # 1. Préparation pour SSIM (Conversion 0 à 1)
    img_np = ((img_t.cpu().squeeze().numpy() + 1) / 2)
    recon_np = ((recon_t.cpu().squeeze().numpy() + 1) / 2)
    
    # 2. Calcul du MSE normalisé par la Baseline
    mse_val = torch.mean((img_t - recon_t)**2).item()
    mse_norm = min(mse_val / MSE_BASELINE, 1.0)
    
    # 3. Calcul du SSIM / DSSIM
    s_score = ssim(img_np, recon_np, data_range=1.0, win_size=7)
    dssim = (1 - s_score) / 2
    
    # Score final 
    return (0.8 * dssim) + (0.2 * mse_norm)

def test():
    if not os.path.exists(MODEL_PATH):
        print(f"Erreur : Modèle {MODEL_PATH} introuvable !")
        return

    # Nettoyage et préparation du dossier de résultats
    if os.path.exists(RESULT_DIR):
        shutil.rmtree(RESULT_DIR)
    os.makedirs(RESULT_DIR)

    # Chargement du modèle entraîné
    model = VAE(LATENT_DIM).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])

    print(f"Analyse en cours... (Baseline MSE: {MSE_BASELINE} | Seuil: {THRESHOLD})")
    anomalies_count = 0

    for filename in os.listdir(TEST_DIR):
        if not filename.lower().endswith(('.jpg', '.jpeg', '.png')):
            continue

        path_mixte = os.path.join(TEST_DIR, filename)
        
        try:
            # L'IA analyse l'image du dossier mixte
            img = Image.open(path_mixte).convert('L')
            img_t = transform(img).unsqueeze(0).to(DEVICE)
            
            with torch.no_grad():
                recon, _, _ = model(img_t)
            
            # Calcul du score d'anomalie hybride
            score = compute_score(img_t, recon)
            
            # DÉCISION DE DÉTECTION
            if score > THRESHOLD:
                # Identification de la photo source originale
                nom_original = filename.replace("roi_", "")
                path_source_frame = os.path.join(SOURCE_ORIGINALE, nom_original)
                
                # Sauvegarde de la frame originale haute qualité pour l'expert SETRAM
                if os.path.exists(path_source_frame):
                    shutil.copy(path_source_frame, os.path.join(RESULT_DIR, nom_original))
                    print(f"[!] DEFECTUEUX : {filename} (Score: {score:.4f})")
                else:
                    shutil.copy(path_mixte, os.path.join(RESULT_DIR, filename))
                    print(f"[!] DEFECTUEUX : {filename} (Original introuvable, copie locale)")
                
                anomalies_count += 1
                
        except Exception as e:
            print(f"Erreur sur le fichier {filename}: {e}")

    print("-" * 30)
    print(f"TERMINÉ : {anomalies_count} anomalies isolées dans '{RESULT_DIR}'.")

if __name__ == "__main__":
    test()