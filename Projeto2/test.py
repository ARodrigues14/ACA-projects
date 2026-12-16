# ===== IMPORTS =====
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, ConcatDataset
from torchvision.utils import make_grid
import matplotlib.pyplot as plt
import numpy as np
from medmnist import INFO
import medmnist
import os
from torchvision.models import inception_v3
from scipy.linalg import sqrtm
from torch.nn.functional import interpolate
import torch.nn.functional as F
import warnings
import torch
from torchmetrics.image.fid import FrechetInceptionDistance
from torch.utils.data import TensorDataset, DataLoader

# Ignorar warnings específicos
warnings.filterwarnings("ignore", category=UserWarning)

# ===== CONFIGURAÇÕES =====
device = torch.device("cpu")
BATCH_SIZE = 128
LATENT_DIM = 100
IMG_SIZE = 28
NUM_RUNS = 2  # Reduzido para testes
NUM_SAMPLES = 2000  # Reduzido para testes

# ===== CARREGAMENTO DOS DADOS =====
data_flag = 'bloodmnist'
info = INFO[data_flag]
DataClass = getattr(medmnist, info['python_class'])

data_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))  # Normalização para [-1, 1]
])

full_dataset = ConcatDataset([
    DataClass(split='train', transform=data_transform, download=True),
    DataClass(split='val', transform=data_transform, download=True),
    DataClass(split='test', transform=data_transform, download=True)
])

dataloader = DataLoader(full_dataset, batch_size=BATCH_SIZE, shuffle=True)

# ===== MODELOS GENERATIVOS =====

# 1. Variational Autoencoder (VAE)
class VAE(nn.Module):
    def __init__(self):
        super().__init__()
        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten()
        )

        self.fc_mu = nn.Linear(64*7*7, LATENT_DIM)
        self.fc_logvar = nn.Linear(64*7*7, LATENT_DIM)

        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(LATENT_DIM, 64*7*7),
            nn.Unflatten(1, (64, 7, 7)),
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 3, stride=2, padding=1, output_padding=1),
            nn.Tanh()
        )

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5*logvar)
        eps = torch.randn_like(std)
        return mu + eps*std

    def forward(self, x):
        x = self.encoder(x)
        mu, logvar = self.fc_mu(x), self.fc_logvar(x)
        z = self.reparameterize(mu, logvar)
        return self.decoder(z), mu, logvar

# 2. DCGAN (Arquiteturas corrigidas para 28x28)
class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.main = nn.Sequential(
            nn.ConvTranspose2d(LATENT_DIM, 256, 4, 1, 0, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(True),

            nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(True),

            nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(True),

            nn.ConvTranspose2d(64, 3, 4, 2, 1, bias=False),
            nn.Tanh()
        )

    def forward(self, input):
        x = self.main(input)
        # Cortar as bordas para obter 28x28 (de 32x32)
        return x[:, :, 2:-2, 2:-2]

class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(3, 64, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(64, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(128, 256, 4, 2, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(256, 1, 3, 1, 0, bias=False),
            nn.Sigmoid()
        )

    def forward(self, input):
        return self.main(input).view(-1)

# 3. Diffusion Model (Implementação simplificada e corrigida)
class DiffusionModel(nn.Module):
    def __init__(self, T=1000):
        super().__init__()
        self.T = T
        self.model = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 3, 3, padding=1)
        )

    def forward(self, x):
        return self.model(x)

# ===== TREINAMENTO =====
def train_model(model_type, dataloader, num_epochs=25):
    if model_type == 'VAE':
        model = VAE().to(device)
        optimizer = optim.Adam(model.parameters(), lr=1e-3)

        for epoch in range(num_epochs):
            total_loss = 0
            for data, _ in dataloader:
                data = data.to(device)
                recon_batch, mu, logvar = model(data)

                # Loss de reconstrução + KL divergence
                BCE = F.mse_loss(recon_batch, data, reduction='sum')
                KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
                loss = BCE + KLD

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            avg_loss = total_loss / len(dataloader.dataset)
            print(f'VAE Epoch {epoch+1}/{num_epochs}, Loss: {avg_loss:.4f}')
        return model

    elif model_type == 'DCGAN':
        G = Generator().to(device)
        D = Discriminator().to(device)
        optimizer_G = optim.Adam(G.parameters(), lr=2e-4)
        optimizer_D = optim.Adam(D.parameters(), lr=2e-4)
        criterion = nn.BCELoss()

        for epoch in range(num_epochs):
            d_losses, g_losses = [], []
            for i, (real_imgs, _) in enumerate(dataloader):
                real_imgs = real_imgs.to(device)
                batch_size = real_imgs.size(0)

                # Treinar Discriminador
                D.zero_grad()

                # Dados reais
                real_label = torch.ones(batch_size, device=device)
                real_output = D(real_imgs)
                real_loss = criterion(real_output, real_label)

                # Dados falsos
                z = torch.randn(batch_size, LATENT_DIM, 1, 1, device=device)
                fake_imgs = G(z)
                fake_label = torch.zeros(batch_size, device=device)
                fake_output = D(fake_imgs.detach())
                fake_loss = criterion(fake_output, fake_label)

                d_loss = real_loss + fake_loss
                d_loss.backward()
                optimizer_D.step()
                d_losses.append(d_loss.item())

                # Treinar Gerador
                G.zero_grad()
                output = D(fake_imgs)
                g_loss = criterion(output, real_label)
                g_loss.backward()
                optimizer_G.step()
                g_losses.append(g_loss.item())

            avg_d_loss = sum(d_losses) / len(d_losses)
            avg_g_loss = sum(g_losses) / len(g_losses)
            print(f'DCGAN Epoch {epoch+1}/{num_epochs}, D_loss: {avg_d_loss:.4f}, G_loss: {avg_g_loss:.4f}')
        return G

    elif model_type == 'DIFFUSION':
        model = DiffusionModel().to(device)
        optimizer = optim.Adam(model.parameters(), lr=1e-3)

        for epoch in range(num_epochs):
            total_loss = 0
            for data, _ in dataloader:
                data = data.to(device)

                # Adicionar ruído gradual
                noise_level = torch.rand(data.size(0), device=device)  # Nível de ruído aleatório [0,1]
                noise = torch.randn_like(data)

                # Broadcasting correto: [batch_size, 1, 1, 1]
                noise_factor = noise_level.view(-1, 1, 1, 1)
                noisy_data = data + noise_factor * noise

                # Predizer o ruído
                pred_noise = model(noisy_data)
                loss = F.mse_loss(pred_noise, noise)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            avg_loss = total_loss / len(dataloader)
            print(f'Diffusion Epoch {epoch+1}/{num_epochs}, Loss: {avg_loss:.4f}')
        return model

# ===== GERAÇÃO DE AMOSTRAS =====
def generate_samples(model, model_type, num_samples):
    samples = []
    with torch.no_grad():
        for i in range(0, num_samples, BATCH_SIZE):
            batch_size = min(BATCH_SIZE, num_samples - i)

            if model_type == 'VAE':
                z = torch.randn(batch_size, LATENT_DIM, device=device)
                gen = model.decoder(z).cpu()

            elif model_type == 'DCGAN':
                z = torch.randn(batch_size, LATENT_DIM, 1, 1, device=device)
                gen = model(z).cpu()

            elif model_type == 'DIFFUSION':
                # Começar com ruído puro
                x = torch.randn(batch_size, 3, IMG_SIZE, IMG_SIZE, device=device)

                # Processo de reversão do ruído (passo a passo)
                for step in range(100):
                    # Diminuir gradualmente o nível de ruído
                    noise_level = 1.0 - (step / 100.0)
                    pred_noise = model(x)
                    x = x - 0.01 * pred_noise

                gen = x.cpu()

            samples.append(gen)

    return torch.cat(samples, dim=0)[:num_samples]

# ===== CÁLCULO DO FID =====
def calculate_fid(real_samples, gen_samples, batch_size=256, num_workers=10):
    # Converter para uint8 em uma única operação
    real_samples = ((real_samples + 1) * 127.5).to(torch.uint8).cpu()
    gen_samples = ((gen_samples + 1) * 127.5).to(torch.uint8).cpu()

    # Inicializar FID na CPU com configurações otimizadas
    fid = FrechetInceptionDistance(feature=2048, normalize=False)

    # Criar DataLoaders para processamento paralelo
    def create_loader(data):
        return DataLoader(
            TensorDataset(data),
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=False,
            persistent_workers=True
        )
    
    # Processar amostras reais
    for batch in create_loader(real_samples):
        fid.update(batch[0], real=True)
    
    # Processar amostras geradas
    for batch in create_loader(gen_samples):
        fid.update(batch[0], real=False)
    
    return fid.compute()

# ===== EXPERIMENTO PRINCIPAL =====
results = {}
for model_type in ['VAE', 'DCGAN', 'DIFFUSION']:
    print(f"\n=== Treinando {model_type} ===")
    fid_scores = []

    for run in range(NUM_RUNS):
        torch.manual_seed(run)  # Seed diferente para cada execução

        # Treinar modelo
        print(f"Execução {run+1}/{NUM_RUNS}")
        model = train_model(model_type, dataloader, num_epochs=2)  # Reduzido para demonstração

        # Gerar amostras
        print("Gerando amostras...")
        idx = torch.randperm(len(full_dataset))[:NUM_SAMPLES]
        real_samples = torch.stack([full_dataset[i][0] for i in idx])
        gen_samples = generate_samples(model, model_type, NUM_SAMPLES)

        # Calcular FID
        print("Calculando FID...")
        fid = calculate_fid(real_samples.to(device), gen_samples.to(device))
        fid_scores.append(fid)
        print(f"Run {run+1}: FID = {fid.item():.2f}")

    results[model_type] = np.mean(fid_scores)

# ===== RESULTADOS FINAIS =====
print("\n=== Resultados Finais ===")
for model, score in results.items():
    print(f"{model}: FID médio = {score:.2f}")

# ===== VISUALIZAÇÃO =====
def plot_samples(samples, title):
    grid = make_grid(samples, nrow=4, normalize=True, padding=2)
    plt.figure(figsize=(10, 10))
    plt.imshow(grid.permute(1, 2, 0))
    plt.title(title)
    plt.axis('off')
    plt.show()

# Treinar modelos rapidamente para visualização
for model_type in ['VAE', 'DCGAN', 'DIFFUSION']:
    print(f"Treinando {model_type} para visualização...")
    model = train_model(model_type, dataloader, num_epochs=20)
    samples = generate_samples(model, model_type, NUM_RUNS)
    plot_samples(samples, f'Amostras Geradas - {model_type}')