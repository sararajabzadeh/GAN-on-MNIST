import torch
import os



def D_train(x, G, D, D_optimizer, criterion, device):
    #=======================Train the discriminator=======================#
    D.zero_grad()

    # train discriminator on real
    x_real = x.to(device)
    # add label smoothing
    y_real = torch.ones(x.shape[0], 1, device=device) * 0.9  # Label smoothing

    D_output = D(x_real)
    D_real_loss = criterion(D_output, y_real)
    D_real_score = D_output

    # train discriminator on fake
    z = torch.randn(x.shape[0], 100, device=device)
    x_fake = G(z)
    # add label smoothing
    y_fake = torch.zeros(x.shape[0], 1, device=device) + 0.1  # Label smoothing

    D_output = D(x_fake)
    
    D_fake_loss = criterion(D_output, y_fake)
    D_fake_score = D_output

    # gradient backprop & optimize ONLY D's parameters
    D_loss = D_real_loss + D_fake_loss
    D_loss.backward()
    # add gradient clipping
    torch.nn.utils.clip_grad_norm_(D.parameters(), max_norm=1.0)
    D_optimizer.step()
        
    return  D_loss.data.item()


def G_train(x, G, D, G_optimizer, criterion, device):
    #=======================Train the generator=======================#
    G.zero_grad()

    z = torch.randn(x.shape[0], 100, device=device)
    y = torch.ones(x.shape[0], 1, device=device)
                 
    G_output = G(z)
    D_output = D(G_output)
    G_loss = criterion(D_output, y)

    # gradient backprop & optimize ONLY G's parameters
    G_loss.backward()
    # add gradient clipping
    torch.nn.utils.clip_grad_norm_(G.parameters(), max_norm=1.0)
    G_optimizer.step()
        
    return G_loss.data.item()



def save_models(G, D, folder):
    torch.save(G.state_dict(), os.path.join(folder,'G.pth'))
    torch.save(D.state_dict(), os.path.join(folder,'D.pth'))


def load_model(G, folder, device):
    ckpt_path = os.path.join(folder,'G.pth')
    ckpt = torch.load(ckpt_path, map_location=device)
    G.load_state_dict({k.replace('module.', ''): v for k, v in ckpt.items()})
    return G

### Least squared GAN ###

def D_train_lsgan(x, G, D, D_optimizer, criterion, device):
    # goal: minimize 0.5 E[(D(x) -1)^2] + 0.5 E[(D(G(z)) - 0)^2]
    # where label = 0 is fake, 1 is real 

    # add noise to data for regularization
    D.zero_grad()
    
    noise = torch.randn_like(x) * 0.1  # add small noise to real data
    x_real = x.to(device) + noise
    y_real = torch.ones(x.shape[0], 1, device=device)
    D_real = D(x_real)
    D_real_loss = criterion(D_real, y_real) * 0.5 

    z = torch.randn(x.shape[0], 100, device=device)
    x_fake = G(z)
    x_fake = x_fake + torch.randn_like(x_fake) * 0.1

    y_fake = torch.zeros(x.shape[0], 1, device=device)
    D_fake = D(x_fake)
    D_fake_loss = criterion(D_fake, y_fake) * 0.5 

    D_loss = D_real_loss + D_fake_loss
    D_loss.backward()
    torch.nn.utils.clip_grad_norm_(D.parameters(), max_norm=1.0) # clip grad for stability
    D_optimizer.step()
    return D_loss.data.item()

def G_train_lsgan(x, G, D, G_optimizer, criterion, device):
    # goal: minimize 0.5 E[(D(G(z)) -1)^2] s.t D output 1 for fake data
    G.zero_grad()
    z = torch.randn(x.shape[0], 100, device=device)
    x_fake = G(z)
    y = torch.ones(x.shape[0], 1, device=device)
    D_fake = D(x_fake)
    G_loss = criterion(D_fake, y) * 0.5
    G_loss.backward()
    torch.nn.utils.clip_grad_norm_(G.parameters(), max_norm=1.0)
    G_optimizer.step()
    return G_loss.data.item()
