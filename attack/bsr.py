import torch
import random
import torchvision.transforms as T
import torch.nn as nn
import torch.optim as optim
import numpy as np
from tqdm import tqdm

class BSRAttack:
    """
    BSR Attack
    'Boosting Adversarial Transferability by Block Shuffle and Rotation'(https://https://arxiv.org/abs/2308.10299)
    
    Arguments:
        model_name (str): the name of surrogate model for attack.
        epsilon (float): the perturbation budget.
        alpha (float): the step size.
        epoch (int): the number of iterations.
        decay (float): the decay factor for momentum calculation.
        num_scale (int): the number of shuffled copies in each iteration.
        num_block (int): the number of block in the image.
        targeted (bool): targeted/untargeted attack.
        random_start (bool): whether using random initialization for delta.
        norm (str): the norm of perturbation, l2/linfty.
        loss (str): the loss function.
        device (torch.device): the device for data. If it is None, the device would be same as model
        
    Official arguments:
        epsilon=16/255, alpha=epsilon/epoch=1.6/255, epoch=10, decay=1., num_scale=10, num_block=3
    """
    
    def __init__(self, 
                model, 
                image=None,
                epsilon = 8 / 255, 
                alpha = 2/255, 
                steps = 10 ,
                target=None, 
                decay = 1.0, 
                random_start=True ,
                norm = 'linfty',
                
                num_scale = 10,
                num_block = 3,                
                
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
        
        self.num_scale = num_scale
        self.num_block = num_block
        

    #TODO: To be continued 
    def attack(self):
        pass

    def init_delta(self, images, **kwargs):
        delta = torch.zeros_like(images).to(self.device)
        if self.random_start:
            if self.norm == 'linfty':
                delta.uniform_(-self.eps, self.eps)
            else:
                delta.normal_(-self.eps, self.eps)
                d_flat = delta.view(delta.size(0), -1)
                n = d_flat.norm(p=2, dim=-1).view(delta.size(0),1,1,1)
                r = torch.zeros_like(images).uniform_(0,1).to(self.device)
                delta *= r/n*self.eps
            img_min = 0.0  # min value of images
            img_max = 1.0  # max value of images
            delta = torch.clamp(delta, img_min - images, img_max - images)
        delta = delta.detach()
        #delta.requires_grad = True
        return delta
    
#---------------------------------------- BSR Part ----------------------------------------------
    def get_length(self, length):
        rand = np.random.uniform(2, size = self.num_block)
        rand_norm = np.round(rand/rand.sum() * length).astype(np.int32)
        rand_norm[rand_norm.argmax()] += length - rand_norm.sum()
        return tuple(rand_norm)
    
    def shuffle_single_dim(self, x, dim):
        lengths = self.get_length(x.size(dim))
        x_strips = list(x.split(lengths, dim = dim))
        random.shuffle(x_strips)
        return x_strips
    
    def image_rotation(sefl, x):
        rotation_transformation = T.RandomRotation(degrees=(-24, 24), interpolation=T.InterpolationMode.BILINEAR)
        return rotation_transformation(x)
    
    def shuffle(self, x):
        dims = [2,3]
        random.shuffle(dims)
        x_strips = self.shuffle_single_dim(x, dims[0])
        return torch.cat([torch.cat(self.shuffle_single_dim(self.image_rotation(x_strip), dim = dims[1]), dim = dims[1]) for x_strip in x_strips], dim = dims[0])
    
    def transform(self, x):
        input_device = x.device
        transformed_list = [self.shuffle(x) for _ in range(self.num_scale)]
        concatenated_output = torch.cat(transformed_list, dim=0)
        return concatenated_output.to(input_device)
    
    def get_loss(self, logits, label):
        loss_func = nn.CrossEntropyLoss()
        return loss_func(logits, label.repeat(self.num_scale)) 
#---------------------------------------- BSR Part ----------------------------------------------


    def perturb_batch(self, images: torch.Tensor, original_labels: torch.Tensor = None) -> torch.Tensor:
        images = images.to(self.device)
        labels = original_labels.to(self.device)
        transformed_images = self.transform(images).to(self.device)
        outputs = self.model(transformed_images)
        if self.target != None:
            target_labels = outputs[:, self.target]

        # loss = nn.CrossEntropyLoss()
        delta = self.init_delta(images)
        momentum = torch.zeros_like(images).detach().to(self.device)
        print("start mifgsm iteration")
     
        for _ in tqdm(range(self.steps)):
            adv_images = (images + delta).detach()
            adv_images.requires_grad = True
            
            adv_images_transform = self.transform(adv_images).to(self.device)
            outputs = self.model(adv_images_transform)

            if self.target != None:
                cost = -self.get_loss(outputs, target_labels)
            else:
                cost = self.get_loss(outputs, labels) # replace the original CE loss with BSR loss

            grad = torch.autograd.grad(
                cost, adv_images, retain_graph=False, create_graph=False
            )[0]

            grad = grad/(torch.mean(torch.abs(grad), dim=(1,2,3), keepdim=True) + 1e-12)
            #momentum = self.decay * momentum + grad
            momentum = (self.decay * momentum + grad).detach()
            
            #adv_images = adv_images.detach() + self.alpha * grad.sign()
            if self.norm == 'linfty':
                delta = delta + self.alpha * momentum.sign()
                delta = torch.clamp(delta, -self.eps, self.eps)

            else:
                grad_norm = torch.norm(momentum.view(momentum.size(0), -1), dim=1).view(-1,1,1,1)
                normalized_grad = momentum/(grad_norm + 1e-20)
                delta = delta + self.alpha * normalized_grad
                
                delta_norms = torch.norm(delta.view(delta.size(0), -1), p=2, dim=1).view(-1,1,1,1)
                delta = delta * (self.eps/(delta_norms + 1e-12)).clamp(max=1.)
            delta = torch.clamp(images + delta, 0, 1) - images

        adv_images = torch.clamp(images + delta, 0, 1)
        return adv_images   