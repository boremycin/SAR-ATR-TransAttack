"""
Reimplementation of MEFA

This code reproduces the method proposed in:

Niu et al., "Enhancing Adversarial Transferability by Balancing 
Exploration and Exploitation", arXiv:2405.16181, 2024.

Link: https://arxiv.org/abs/2405.16181

This is an unofficial implementation and is not affiliated with the original authors.
"""

from tkinter import TRUE, image_names
from typing_extensions import TypeGuard #type: ignore
from pytorch_image_classification import models
from pytorch_image_classification.utils.dist import get_rank
import torch
import numpy as np
from tqdm import tqdm #type: ignore
import torch.nn as nn
import torch.optim as optim

class MEFAttack:
    def __init__(self, 
                 model, 
                 image=None, 
                 epsilon = 8 / 255,
                 alpha = 2/255, 

                 inner_mu = 0.9,
                 outer_mu = 0.5,
                 kesai = 0.15,
                 gamma = 2,
                 sample_num = 20,

                 steps = 10,
                 decay = 1.0, 
                 random_start=True,
                 target=None, 
                 norm = 'linfty',
                 device=None):
        self.model = model
        self.device = device if device is not None else torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        if image is not None:  # single image mode
            if isinstance(image, np.ndarray):
                self.x = torch.from_numpy(image).float().to(self.device)
            else:
                self.x = image.clone().to(self.device)
            self.x = self.x/255
        self.eps = epsilon
        self.alpha = alpha
        self.steps = steps
        self.target = target
        self.decay = decay
        self.random_start = random_start
        self.norm = norm
        self.model.eval()

        self.inner_mu = inner_mu
        self.outer_mu = outer_mu
        self.kesai = kesai
        self.gamma = gamma
        self.sample_num =sample_num

    #TODO: To be continued 
    def attack(self):
        pass

    def perturb_batch(self, images: torch.Tensor, original_labels: torch.Tensor = None) -> torch.Tensor:
        images = images.to(self.device)
        labels = original_labels.to(self.device)
        outputs = self.model(images)
        if self.target != None:
            target_labels = outputs[:, self.target]

        grad_pre = torch.zeros_like(images)
        grad_t = torch.zeros_like(images)
        b, c, h, w = images.shape
        grad_list = torch.zeros([self.sample_num, b, c, h, w]).to(self.device)
        grad_pgia = torch.zeros([self.sample_num, b, c, h, w]).to(self.device)

        img = images.clone()
    
        print("start mefa iteration")
     
        for _ in tqdm(range(self.steps)):
            img_x = img.clone().detach()
            for k in range(self.sample_num):
                img_near = img_x + torch.rand_like(img_x).uniform_(-self.gamma * self.eps, self.gamma * self.eps)
                img_min = img_near + self.kesai * self.eps * (grad_pgia[k])
                img_min.requires_grad_(True)
                logits = self.model(img_min)
                loss = nn.CrossEntropyLoss(reduction='mean')(logits, labels)
                loss.backward()
                grad_list[k] = img_min.grad.detach().clone()
                img_min.grad.zero_()
            grad = (1/self.sample_num) * grad_list
            grad_pgia = ((grad / torch.mean(torch.abs(grad), (2,3,4), keepdim=True)) - self.inner_mu * grad_pgia)
            grad_t = grad.sum(0)
            grad_t = grad_t / torch.mean(torch.abs(grad_t), (1,2,3), keepdim=True)
            input_grad = grad_t + self.outer_mu * grad_pre
            grad_pre = input_grad
            input_grad = input_grad / torch.mean(torch.abs(input_grad), (1,2,3), keepdim=True)

            img = img.data + self.alpha * torch.sign(input_grad)
            img = torch.where(img > images + self.eps, images + self.eps, img)
            img = torch.where(img < images - self.eps, images - self.eps, img)
            img = torch.clamp(img, 0, 1)

        return img   