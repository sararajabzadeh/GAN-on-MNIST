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

# def D_train_lsgan(x, G, D, D_optimizer, criterion, device):
#     """
#     LSGAN Discriminator training
#     Based on CS231n Stanford and shayneobrien/generative-models
#     D_loss = 0.5 * mean((D(x) - 1)^2) + 0.5 * mean((D(G(z)) - 0)^2)
    
#     CRITICAL: Using torch.mean directly, NOT criterion!
#     """
#     D.zero_grad()
    
#     # Train on real data - expect output close to 1
#     x_real = x.to(device)
#     D_real = D(x_real)
#     # LSGAN: 0.5 * mean((D(x) - 1)^2)
#     D_real_loss = 0.5 * torch.mean((D_real - 1.0) ** 2)

#     # Train on fake data - expect output close to 0  
#     z = torch.randn(x.shape[0], 100, device=device)
#     x_fake = G(z).detach()  # CRITICAL: detach to avoid backprop through G
#     D_fake = D(x_fake)
#     # LSGAN: 0.5 * mean((D(G(z)) - 0)^2)
#     D_fake_loss = 0.5 * torch.mean(D_fake ** 2)

#     # Total discriminator loss
#     D_loss = D_real_loss + D_fake_loss
#     D_loss.backward()
#     torch.nn.utils.clip_grad_norm_(D.parameters(), max_norm=1.0)
#     D_optimizer.step()
    
#     return D_loss.item()

# def G_train_lsgan(x, G, D, G_optimizer, criterion, device):
#     """
#     LSGAN Generator training
#     G_loss = 0.5 * mean((D(G(z)) - 1)^2)
    
#     Generator wants discriminator to output 1 for fake data
#     """
#     G.zero_grad()
    
#     # Generate fake samples
#     z = torch.randn(x.shape[0], 100, device=device)
#     x_fake = G(z)
#     D_fake = D(x_fake)
    
#     # LSGAN: 0.5 * mean((D(G(z)) - 1)^2)
#     G_loss = 0.5 * torch.mean((D_fake - 1.0) ** 2)
#     G_loss.backward()
#     torch.nn.utils.clip_grad_norm_(G.parameters(), max_norm=1.0)
#     G_optimizer.step()
    
#     return G_loss.item()

def D_train_lsgan(x, G, D, D_optimizer, criterion, device):
    D.zero_grad()
    
    # Train on real data - target is a "soft" 1.0 (e.g., 0.9)
    x_real = x.to(device)
    D_real_out = D(x_real)
    # CRITICAL CHANGE: Use soft labels instead of hard ones.
    real_labels = torch.full_like(D_real_out, 0.9, device=device) 
    D_real_loss = criterion(D_real_out, real_labels)

    # Train on fake data - target is a "soft" 0.0 (e.g., 0.1 or 0.0)
    z = torch.randn(x.shape[0], 100, device=device)
    x_fake = G(z).detach()
    D_fake_out = D(x_fake)
    fake_labels = torch.full_like(D_fake_out, 0.1, device=device)
    D_fake_loss = criterion(D_fake_out, fake_labels)

    # Total discriminator loss
    D_loss = D_real_loss + D_fake_loss
    D_loss.backward()
    torch.nn.utils.clip_grad_norm_(D.parameters(), max_norm=1.0)
    D_optimizer.step()
    
    return D_loss.item()

def G_train_lsgan(x, G, D, G_optimizer, criterion, device):
    G.zero_grad()
    
    # Generate fake samples
    z = torch.randn(x.shape[0], 100, device=device)
    x_fake = G(z)
    D_fake_out = D(x_fake)
    
    # Generator wants the discriminator to think its fake images are real.
    real_labels = torch.full_like(D_fake_out, 0.9, device=device)
    G_loss = criterion(D_fake_out, real_labels)
    
    G_loss.backward()
    torch.nn.utils.clip_grad_norm_(G.parameters(), max_norm=1.0)
    G_optimizer.step()
    
    return G_loss.item()

# ============= WGAN-GP =============
def compute_gradient_penalty(C, real_samples, fake_samples, device):
    """
    Calculates the gradient penalty loss for WGAN-GP.
    Interpolates between real and fake samples and computes ||∇C(x̂)|| - 1
    """
    batch_size = real_samples.size(0)
    # Random weight term for interpolation between real and fake samples
    # alpha should have shape (batch_size, 1) to broadcast correctly with (batch_size, feature_dim)
    alpha = torch.rand(batch_size, 1, device=device)
    
    # Get random interpolation between real and fake samples
    # The `alpha` tensor will automatically broadcast to the shape of real_samples.
    # The .expand_as() call is removed as it's not robust.
    interpolates = (alpha * real_samples + (1 - alpha) * fake_samples).requires_grad_(True)
    
    # Calculate critic scores on interpolated samples
    c_interpolates = C(interpolates)
    
    # Get gradient w.r.t. interpolates
    gradients = torch.autograd.grad(
        outputs=c_interpolates,
        inputs=interpolates,
        grad_outputs=torch.ones_like(c_interpolates),
        create_graph=True,
        retain_graph=True,
    )[0]
    
    gradients = gradients.view(batch_size, -1)
    gradient_norm = gradients.norm(2, dim=1)
    gradient_penalty = ((gradient_norm - 1) ** 2).mean()
    return gradient_penalty

def C_train_wgan_gp(x, G, C, C_optimizer, device, lambda_gp=10):
    """
    WGAN-GP Critic training.
    Loss: E[C(fake)] - E[C(real)] + λ * gradient_penalty
    Critic maximizes C(real) - C(fake), so we minimize the negative.
    """
    C.zero_grad()
    batch_size = x.shape[0]
    
    # Real samples
    x_real = x.to(device)
    C_real = C(x_real)
    
    # Fake samples
    z = torch.randn(batch_size, 100, device=device)
    x_fake = G(z).detach()
    C_fake = C(x_fake)
    
    # Gradient penalty
    gp = compute_gradient_penalty(C, x_real, x_fake, device)
    
    # Critic loss
    C_loss = C_fake.mean() - C_real.mean() + lambda_gp * gp
    
    C_loss.backward()
    C_optimizer.step()
    
    return C_loss.item(), C_real.mean().item(), C_fake.mean().item()

def G_train_wgan_gp(x, G, C, G_optimizer, device):
    """
    WGAN-GP Generator training.
    Loss: -E[C(G(z))]
    Generator wants to maximize C(fake), so minimize negative.
    """
    G.zero_grad()
    batch_size = x.shape[0]
    
    z = torch.randn(batch_size, 100, device=device)
    x_fake = G(z)
    C_fake = C(x_fake)
    
    # Generator wants to maximize C(fake) = minimize -C(fake)
    G_loss = -C_fake.mean()
    
    G_loss.backward()
    G_optimizer.step()
    
    return G_loss.item()