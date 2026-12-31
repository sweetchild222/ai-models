import os
import torch
import torch.nn as nn

from encoder import Encoder
from decoder import Decoder
from model import Model

import matplotlib.pyplot as plt
from PIL import Image
from torchvision.datasets import MNIST
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def create_model(x_dim, hidden_dim, latent_dim):

    encoder = Encoder(input_dim=x_dim, hidden_dim=hidden_dim, latent_dim=latent_dim)
    decoder = Decoder(latent_dim=latent_dim, hidden_dim=hidden_dim, output_dim=x_dim)
    return Model(Encoder=encoder, Decoder=decoder).to(device)


def create_dataloader():

    batch_size = 100

    dataset = MNIST(root='./', transform=transforms.Compose([transforms.ToTensor()]), train=True, download=True)
    
    return DataLoader(dataset=dataset, batch_size=batch_size, shuffle=True, pin_memory=True, num_workers=4), dataset.data.shape


def loss_function(x, x_hat, mean, log_var):

    reproduction_loss = nn.functional.binary_cross_entropy(x_hat, x, reduction='sum')
    KLD = - 0.5 * torch.sum(1+ log_var - mean.pow(2) - log_var.exp())
    
    return (reproduction_loss + KLD) / x.shape[-1]


def train(model, dataloader, data_shape):
    
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    model.train()
    epochs = 10
    
    for epoch in range(epochs):

        total_loss = 0
        total_count = 0

        for index, (x, _) in enumerate(dataloader):
            
            x = x.view(x.size(0), -1).to(device)

            optimizer.zero_grad()

            x_hat, mean, log_var = model(x)
            
            loss_val = loss_function(x, x_hat, mean, log_var)

            total_loss += loss_val.item()
            total_count += x.size(0)

            loss_val.backward()
            optimizer.step()
            
            if index == (len(dataloader) - 1) and (epochs == epoch + 1) :
                generate(x_hat[0:10].view(-1, data_shape[-1], data_shape[-1]))
    
        print("epoch: " + str(epoch + 1) + "/" + str(epochs) + "\tavg loss: " + str(total_loss / total_count))


def generate(recon_images):

    with torch.no_grad():
    
        generated_path = './generated'
        
        if not os.path.exists(generated_path):
            os.makedirs(generated_path)

        i = 0

        for image in recon_images:

            file_path = generated_path + '/' + str(i) + '.png'
            plt.imsave(file_path, image.cpu().numpy())
            print(file_path)
            i += 1

def main():

    latent_dim = 200
    hidden_dim = 400

    dataloader, data_shape = create_dataloader()

    model = create_model(x_dim=data_shape[-1]**2, hidden_dim=hidden_dim, latent_dim=latent_dim)

    train(model, dataloader, data_shape)

main()