import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt
import os
from moviepy.editor import VideoFileClip

def pipeline_pretraitement_complet(video_path):
    """
    Pipeline industriel de prétraitement audio pour détection de défaillances.
    Cible : vd_setram.mp4 -> Extraction -> Features (.npy) -> Rapport (.png)
    """
    
    # --- CONFIGURATION DES CHEMINS ---
    output_dir = "resultats_ia"
    temp_audio = "temp_audio_extract.wav"
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    if not os.path.exists(video_path):
        print(f"❌ ERREUR : Le fichier {video_path} est introuvable.")
        return

    print(f"🚀 Lancement du prétraitement pour : {video_path}")

    try:
        # --- 1. EXTRACTION AUDIO (ROBUSTE) ---
        # Utilisation de MoviePy pour garantir la lecture du MP4
        print("1/5 - Extraction de la piste audio...")
        clip = VideoFileClip(video_path)
        clip.audio.write_audiofile(temp_audio, codec='pcm_s16le', verbose=False, logger=None)
        
        # --- 2. CHARGEMENT ET NETTOYAGE ---
        print("2/5 - Chargement et normalisation du signal...")
        y, sr = librosa.load(temp_audio, sr=22050)
        
        # Normalisation pour égaliser les niveaux d'entrée
        y_norm = librosa.util.normalize(y)
        
        # --- 3. EXTRACTION DES FEATURES (POUR VAE) ---
        print("3/5 - Calcul des coefficients MFCC (Signature IA)...")
        # n_mfcc=13 est le standard pour capturer le timbre sonore
        mfcc = librosa.feature.mfcc(y=y_norm, sr=sr, n_mfcc=13, hop_length=512)
        
        # --- 4. SAUVEGARDE DES DONNÉES BINAIRES ---
        print("4/5 - Sauvegarde des données .npy...")
        filename_base = os.path.splitext(os.path.basename(video_path))[0]
        path_npy = os.path.join(output_dir, f"features_{filename_base}.npy")
        
        # On transpose (.T) pour avoir le format (Samples, Features) prêt pour l'IA
        np.save(path_npy, mfcc.T)
        
        # --- 5. GÉNÉRATION DU RAPPORT VISUEL ---
        print("5/5 - Génération du graphique de contrôle...")
        plt.figure(figsize=(14, 10))

        # Sous-intrigue 1 : Spectrogramme de Mel (Vision fréquentielle)
        plt.subplot(2, 1, 1)
        S = librosa.feature.melspectrogram(y=y_norm, sr=sr, n_mels=128)
        S_db = librosa.power_to_db(S, ref=np.max)
        librosa.display.specshow(S_db, sr=sr, x_axis='time', y_axis='mel', cmap='magma')
        plt.title(f"Analyse Spectrale : {filename_base}")
        plt.colorbar(format='%+2.0f dB')

        # Sous-intrigue 2 : MFCC (Vision IA)
        plt.subplot(2, 1, 2)
        librosa.display.specshow(mfcc, x_axis='time')
        plt.title("Coefficients MFCC (Données envoyées au VAE)")
        plt.colorbar()

        plt.tight_layout()
        
        # Sauvegarde de l'image
        path_img = os.path.join(output_dir, f"rapport_{filename_base}.png")
        plt.savefig(path_img)
        
        print(f"\n✅ TERMINÉ AVEC SUCCÈS")
        print(f"📁 Fichier IA : {path_npy}")
        print(f"🖼️ Rapport visuel : {path_img}")
        
        plt.show()

    except Exception as e:
        print(f"⚠️ Une erreur est survenue : {str(e)}")
        
    finally:
        # Nettoyage automatique du fichier temporaire
        if os.path.exists(temp_audio):
            clip.close()
            os.remove(temp_audio)

# --- POINT D'ENTRÉE ---
if __name__ == "__main__":
    # Nom exact de ta vidéo
    ma_video = "vd_setram.mp4"
    pipeline_pretraitement_complet(ma_video)