from email.mime import image

import torch
import torch.nn.functional as F
from pathlib import Path
import sys
import argparse
from tqdm import tqdm

FILE = Path(__file__).resolve()
ROOT = FILE.parents[1]
if str(ROOT) not in sys.path: sys.path.append(str(ROOT))

from train import (
    load_config,
    create_dataloader,
    create_model,
    create_optimizer,
    create_scheduler,
    create_loss,
    get_default_config,
)

from pytorch_image_classification.utils import (
    create_logger,
    AverageMeter,
)
def parse_args(): 
    parser = argparse.ArgumentParser( description="Adversarial Fine-tuning" )  
    parser.add_argument( "--config", type=str, default=str(ROOT / "configs/mstar/vgg.yaml") ) 
    parser.add_argument( "--model", type=str, default="vgg" ) 
    parser.add_argument( "--weight", type=str, default=str(ROOT / "weights/mstar/vgg.pth") ) 
    parser.add_argument( "--output", type=str, default=str(ROOT / "defense_result/vgg_pgd") ) 
    parser.add_argument( "--epochs", type=int, default=500 ) 
    parser.add_argument( "--eps", type=float, default=16 / 255 )
    parser.add_argument( "--save_freq", type=int, default=25) 
    return parser.parse_args()

def fgsm_attack(model, images, labels, eps, criterion):
    images = images.clone().detach()
    labels = labels.detach()
    images.requires_grad = True

    outputs = model(images)

    loss = criterion(outputs, labels)
    model.zero_grad()
    loss.backward()

    adv_images = images + eps * images.grad.sign()
    # adv_images = torch.clamp(adv_images, 0, 1)
    return adv_images.detach()

def pgd_attack(model, images, labels, eps, criterion, steps = 10, alpha = 32/255):
    images = images.clone().detach()
    labels = labels.detach()
    
    adv_images = images.clone().detach()
    print('start PGD attack iterations')
    for _ in tqdm(range(steps)):
        adv_images.requires_grad = True
        outputs = model(adv_images)
        cost = criterion(outputs, labels)
        
        grad = torch.autograd.grad(cost, adv_images, retain_graph=False, create_graph=False)[0]
        
        adv_images = adv_images.detach() + alpha * grad.sign()
        delta = torch.clamp(adv_images - images, -eps, eps)
        adv_images = images + delta
    
    return adv_images.detach()
        
    
def load_at_config(config_path): 
    config = get_default_config() 
    config.merge_from_file(config_path) 
    config.freeze() 
    return config

def train_adv():
    args = parse_args()
    
    config = load_at_config(args.config)
    device = torch.device(config.device)

    output_dir = Path("defense_result/vgg")
    output_dir.mkdir(parents=True, exist_ok=True)

    logger = create_logger(
        name="AT",
        distributed_rank=0,
        output_dir=output_dir,
        filename='train.log'
    )
    
    logger.info("===== Adversarial Training =====") 
    logger.info(f"Config : {args.config}") 
    logger.info(f"Weight : {args.weight}") 
    logger.info(f"Epochs : {args.epochs}") 
    logger.info(f"Eps : {args.eps}")

    train_loader, val_loader = create_dataloader(
        config,
        is_train=True
    )

    model = create_model(config)
    checkpoint = torch.load(
        args.weight,
        map_location="cpu"
    )

    if "model" in checkpoint:
        model_checkpoint = checkpoint["model"]
    else:
        model_checkpoint = checkpoint
    
    # Remove metadata keys that are not part of the model state dict
    filtered_checkpoint = {k: v for k, v in model_checkpoint.items() 
                          if not k.startswith('total_')}
    
    model.load_state_dict(filtered_checkpoint, strict=False)
    
    model = model.to(device)
    optimizer = create_optimizer(config, model)

    scheduler = create_scheduler(
        config,
        optimizer,
        steps_per_epoch=len(train_loader)
    )

    criterion_train, criterion_val = create_loss(config)

    logger.info("Start Adversarial Fine-tuning")
    for epoch in range(args.epochs):
        model.train()
        loss_meter = AverageMeter()
        for step, (images, labels) in enumerate(train_loader):
            images = images.to(device)
            labels = labels.to(device)
          
            adv_images = pgd_attack(
                model,
                images,
                labels,
                args.eps,
                criterion=criterion_train
            )
            outputs = model(adv_images)
            
            loss = criterion_train(outputs, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            loss_meter.update(loss.item(), images.size(0))
        
            clean_outputs = model(images)
            _, clean_predicted = torch.max(clean_outputs.data, 1)
            acc = (clean_predicted == labels).sum().item() / labels.size(0)

            if step % 20 == 0:
                logger.info(
                    f"Epoch [{epoch+1}/{args.epochs}] "
                    f"Step [{step}/{len(train_loader)}] "
                    f"Loss {loss_meter.avg:.4f} "
                    f"Acc {acc}"
                )
        if (epoch + 1) % args.save_freq == 0:
            save_path = ( output_dir / f"{args.model}_at_epoch{epoch+1}.pth" )
            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": epoch + 1,
                },
                save_path
            )
            logger.info(f"Saved to {save_path}")
    logger.info("Adversarial Training Finished")


if __name__ == "__main__":
    train_adv()

