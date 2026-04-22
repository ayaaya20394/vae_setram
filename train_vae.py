import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
import os
from PIL import Image

# ==========================================
# CONFIGURATION
# ==========================================
TRAIN_DIR = "dataset/normal"
MODEL_PATH = "vae_rail_setram.pth"
LATENT_DIM = 256
EPOCHS = 100 
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
DEVICE = torch.device("cpu")

# ==========================================
# STRUCTURE DU VAE
# ==========================================
class VAE(nn.Module):
    def __init__(self, latent_dim):
        super(VAE, self).__init__()
        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 4, stride=2, padding=1), 
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten()
        )
        
        self.fc_mu = nn.Linear(128 * 32 * 32, latent_dim)
        self.fc_logvar = nn.Linear(128 * 32 * 32, latent_dim)
        self.fc_decode = nn.Linear(latent_dim, 128 * 32 * 32)
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.Unflatten(1, (128, 32, 32)),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 1, 4, stride=2, padding=1),
            nn.Tanh()
        )

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        h = self.encoder(x)
        mu, logvar = self.fc_mu(h), self.fc_logvar(h)
        z = self.reparameterize(mu, logvar)
        return self.decoder(self.fc_decode(z)), mu, logvar

# ==========================================
# FONCTION D'ENTRAÎNEMENT
# ==========================================
def train():
    # Transformation stricte : pas de Flip pour garder le contexte rail
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])
    
    if not os.path.exists(TRAIN_DIR):
        print(f"Erreur : Le dossier {TRAIN_DIR} n'existe pas.")
        return

    print("Chargement des images en mémoire...")
    img_files = [f for f in os.listdir(TRAIN_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    dataset = [transform(Image.open(os.path.join(TRAIN_DIR, f)).convert('L')) for f in img_files]
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    model = VAE(LATENT_DIM).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    print(f"Lancement de l'apprentissage (MSE Mean + KLD) sur {EPOCHS} époques.")

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        
        for i, batch in enumerate(dataloader):
            img = batch.to(DEVICE)
            
            # Forward
            recon, mu, logvar = model(img)
            
            # --- CALCUL DE LA PERTE NORMALISÉE ---
            mse = nn.functional.mse_loss(recon, img, reduction='mean')
            
            # KLD divisé par la taille du batch
            kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
            kld = kld / img.size(0)
            
            # Total Loss
            loss = mse + kld
            
            # Backward
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
            if i % 10 == 0:
                print(f"Époque [{epoch+1}/{EPOCHS}] | Batch [{i}/{len(dataloader)}] | Loss: {loss.item():.6f}")
        
        avg_loss = total_loss / len(dataloader)
        print(f"===> FIN ÉPOQUE {epoch+1} | Loss Moyenne: {avg_loss:.6f}")
        
        # Sauvegarde intermédiaire toutes les 10 époques
        if (epoch + 1) % 10 == 0:
            torch.save(model.state_dict(), MODEL_PATH)

    # Sauvegarde finale
    torch.save(model.state_dict(), MODEL_PATH)
    print(f"TERMINÉ. Modèle sauvegardé : {MODEL_PATH}")

if __name__ == "__main__":
    train()