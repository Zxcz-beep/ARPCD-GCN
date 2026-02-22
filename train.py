# -*- coding: utf-8 -*-

import os
import random
import csv
import warnings

import torch
import torch.nn as nn
import torch.optim as optim
import torch.multiprocessing as mp
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from torchvision.transforms import transforms

import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.metrics import mean_absolute_error, mean_squared_error
import torch.nn.functional as F

from config import Config
from dataset import CustomDataset as Dataset
from modelsk import ResNet50_CA, GCN, RegionVisionTransformer, VGAE


# ========================================================================================
random.seed(Config.SEED)
np.random.seed(Config.SEED)
torch.manual_seed(Config.SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(Config.SEED)
    torch.cuda.manual_seed_all(Config.SEED)

warnings.filterwarnings("ignore")
if torch.cuda.is_available():
    torch.cuda.empty_cache()
torch.multiprocessing.set_sharing_strategy('file_system')

torch.hub.set_dir(Config.TORCH_HUB_DIR)

if not os.path.exists(Config.CHECKPOINT_DIR):
    os.makedirs(Config.CHECKPOINT_DIR)
if not os.path.exists(Config.LOG_DIR):
    os.makedirs(Config.LOG_DIR)

def setup(rank, world_size):
    os.environ['MASTER_ADDR'] = Config.MASTER_ADDR
    os.environ['MASTER_PORT'] = Config.MASTER_PORT
    dist.init_process_group("gloo", rank=rank, world_size=world_size)

def cleanup():
    dist.destroy_process_group()


# ========================================================================================
def compute_infonce_loss(fact_rep, fact_rep_aug, neg_reps, tau):
    sim_pos = F.cosine_similarity(fact_rep, fact_rep_aug, dim=-1) / tau
    sim_negs = [F.cosine_similarity(fact_rep, neg, dim=-1) / tau for neg in neg_reps]
    sim_negs_exp_sum = sum([torch.exp(sim_neg) for sim_neg in sim_negs])
    
    loss = -torch.log(torch.exp(sim_pos) / (torch.exp(sim_pos) + sim_negs_exp_sum + 1e-8))
    return loss.mean()

# ========================================================================================
# ========================================================================================
def train(rank, world_size, df, train_image_path_list, train_label_list, val_image_path_list, val_label_list):
    setup(rank, world_size)
    device = torch.device(rank)

    net_model = ResNet50_CA(num_classes=Config.NUM_CLASSES).to(device)
    if os.path.exists(Config.RESNET_WEIGHTS_PATH):
        net_model.load_state_dict(torch.load(Config.RESNET_WEIGHTS_PATH, map_location='cpu'))
    net_model = DDP(net_model, device_ids=[rank], find_unused_parameters=True)

    gcn_model = GCN(
        hidden_channels=Config.GCN_HIDDEN_CHANNELS, 
        num_classes=Config.NUM_CLASSES, 
        num_node_features=Config.NODE_FEATURES,
        spatial_edges_path=Config.SPATIAL_EDGES_PATH,
        regions_map=Config.REGIONS_MAP
    ).to(device)
    gcn_model = DDP(gcn_model, device_ids=[rank], find_unused_parameters=True)

    region_transformer_model = RegionVisionTransformer(
        in_channels=Config.TF_IN_CHANNELS, embed_dim=Config.TF_EMBED_DIM, 
        num_heads=Config.TF_NUM_HEADS, depth=Config.TF_DEPTH, 
        num_regions=Config.TF_NUM_REGIONS, img_size=Config.REGION_IMG_SIZE
    ).to(device)
    region_transformer_model = DDP(region_transformer_model, device_ids=[rank], find_unused_parameters=True)

    vgae_model = VGAE(input_dim=Config.NODE_FEATURES, hidden_dim=Config.NODE_FEATURES, z_dim=250)
    if os.path.exists(Config.VGAE_WEIGHTS_PATH):
        vgae_model.load_state_dict(torch.load(Config.VGAE_WEIGHTS_PATH, map_location='cpu'))
        vgae_model.to(device)
        vgae_model.eval()
        if rank == 0: print("Successfully loaded pretrained VGAE weights.")

    optimizer = getattr(optim, Config.OPTIMIZER_NAME)(
        list(net_model.parameters()) + list(gcn_model.parameters()) + list(region_transformer_model.parameters()),
        lr=Config.LR
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, Config.SCHEDULER_T0, Config.SCHEDULER_T_MULT
    )
    criterion_mse = nn.MSELoss()

    train_transform = transforms.Compose([
        transforms.Resize((Config.FULL_IMG_SIZE, Config.FULL_IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=Config.NORM_MEAN, std=Config.NORM_STD)
    ])
    val_transform = transforms.Compose([
        transforms.Resize((Config.FULL_IMG_SIZE, Config.FULL_IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=Config.NORM_MEAN, std=Config.NORM_STD)
    ])
    
    train_data = Dataset(img_path=train_image_path_list, label_value=train_label_list, transform=train_transform)
    val_data = Dataset(img_path=val_image_path_list, label_value=val_label_list, transform=val_transform)

    train_sampler = DistributedSampler(train_data, num_replicas=world_size, rank=rank)
    val_sampler = DistributedSampler(val_data, num_replicas=world_size, rank=rank)

    train_loader = DataLoader(train_data, batch_size=Config.BATCHSIZE, sampler=train_sampler, num_workers=Config.NUM_WORKERS)
    val_loader = DataLoader(val_data, batch_size=Config.BATCHSIZE, sampler=val_sampler, num_workers=Config.NUM_WORKERS)

    best_mae = float('inf')
    start_epoch = 0

    if os.path.exists(Config.CHECKPOINT_PATH):
        checkpoint = torch.load(Config.CHECKPOINT_PATH, map_location=device)
        if rank == 0:
            net_model.module.load_state_dict(checkpoint['net_model_state_dict'])
            gcn_model.module.load_state_dict(checkpoint['gcn_model_state_dict'])
            region_transformer_model.module.load_state_dict(checkpoint['region_transformer_model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            start_epoch = checkpoint['epoch'] + 1
            best_mae = checkpoint['best_mae']

    if rank == 0:
        with open(Config.LOG_CSV_PATH, 'a', newline='') as csvfile:
            writer = csv.writer(csvfile)
            if start_epoch == 0:
                writer.writerow(['Epoch', 'Train Loss', 'Train MAE', 'Train RMSE', 'Validation Loss', 'Validation MAE', 'Validation RMSE'])

    is_frozen = False
    for epoch in range(start_epoch, Config.EPOCHS):
        net_model.train()
        gcn_model.train()
        region_transformer_model.train()
        
        train_sampler.set_epoch(epoch)
        running_loss, train_preds, train_labels = 0.0, [], []

        pbar = tqdm(train_loader, desc=f'Epoch {epoch + 1} Training', disable=(rank != 0))

        for batch_idx, batch in enumerate(pbar):
            optimizer.zero_grad()

            full_images_list = batch['full_face_images']
            region_images_list_list = batch['region_images_list']
            labels = batch['label'].float().to(device)

            if not full_images_list: continue

            full_images_tensor = torch.stack(full_images_list).squeeze(1).to(device)
            _, full_image_features = net_model(full_images_tensor)
            full_image_features_list = full_image_features.tolist()

            all_features_dict = {}
            for k in range(len(full_images_list)):
                full_image_features = torch.tensor(full_image_features_list[k]).to(device)
                region_images = region_images_list_list[k]

                region_images_tensor = torch.stack(region_images).squeeze(1).to(device)
                region_features = region_transformer_model(region_images_tensor)

                region_features_list = list(torch.unbind(region_features, dim=0))
                region_features_list.append(full_image_features)

                for region_idx, region_feat in enumerate(region_features_list):
                    if region_idx not in all_features_dict:
                        all_features_dict[region_idx] = []
                    all_features_dict[region_idx].append(region_feat.unsqueeze(0)) # [1, D]

            node_features = []
            for region_idx in range(len(all_features_dict)):
                seq_feat = torch.cat(all_features_dict[region_idx], dim=0) # [T, D]
                node_features.append(seq_feat.unsqueeze(0)) # [1, T, D]

            if not node_features: continue
            
            # GCN 传入序列矩阵 x_seq: [num_regions, T, D]
            x_seq = torch.cat(node_features, dim=0)
            
            fact_pred, core_pred, env_pred, fact_rep, core_rep, env_rep, final_learned_scores, prior_scores = gcn_model(
                x_seq=x_seq, vgae_model=vgae_model
            )


            loss_task = criterion_mse(fact_pred.squeeze(), labels)
            
            #  Invariance Loss
            loss_inv = criterion_mse(env_pred, fact_pred.detach())
            
            #
            fact_rep_aug = F.dropout(fact_rep, p=0.1, training=True) # positive sample
            neg_reps = [core_rep, env_rep]
            loss_con = compute_infonce_loss(fact_rep, fact_rep_aug, neg_reps, tau=Config.INFONCE_TAU)
            

            loss_guidance = criterion_mse(final_learned_scores, prior_scores.detach())

            total_loss = (Config.LAMBDA_TASK * loss_task) + \
                         (Config.LAMBDA_INV * loss_inv) + \
                         (Config.LAMBDA_CON * loss_con) + \
                         (Config.LAMBDA_GUIDANCE * loss_guidance)

            total_loss = total_loss / Config.ACCUMULATION_STEPS
            total_loss.backward()

            if (batch_idx + 1) % Config.ACCUMULATION_STEPS == 0:
                optimizer.step()
                optimizer.zero_grad()

            running_loss += total_loss.item() * Config.ACCUMULATION_STEPS
            train_preds.extend(fact_pred.squeeze().detach().cpu().numpy().flatten())
            train_labels.extend(labels.squeeze().cpu().numpy().flatten())
            
            if rank == 0: 
                pbar.set_postfix(loss=f"{total_loss.item() * Config.ACCUMULATION_STEPS:.4f}")

        train_loss = running_loss / len(train_loader) if len(train_loader) > 0 else 0
        train_mae = mean_absolute_error(train_labels, train_preds) if train_labels else 0
        train_rmse = np.sqrt(mean_squared_error(train_labels, train_preds)) if train_labels else 0

        # --- Validation ---
        net_model.eval()
        gcn_model.eval()
        region_transformer_model.eval()
        val_loss, val_preds, val_labels = 0.0, [], []
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(tqdm(val_loader, desc=f'Epoch {epoch + 1} Validation', disable=(rank != 0))):
                full_images_list = batch['full_face_images']
                region_images_list_list = batch['region_images_list']
                labels = batch['label'].float().to(device)

                if not full_images_list: continue

                full_images_tensor = torch.stack(full_images_list).squeeze(1).to(device)
                _, full_image_features = net_model(full_images_tensor)
                full_image_features_list = full_image_features.tolist()

                all_features_dict = {}
                for k in range(len(full_images_list)):
                    full_image_features = torch.tensor(full_image_features_list[k]).to(device)
                    region_images = region_images_list_list[k]
                    region_images_tensor = torch.stack(region_images).squeeze(1).to(device)
                    region_features = region_transformer_model(region_images_tensor)

                    region_features_list = list(torch.unbind(region_features, dim=0))
                    region_features_list.append(full_image_features)

                    for region_idx, region_feat in enumerate(region_features_list):
                        if region_idx not in all_features_dict: all_features_dict[region_idx] = []
                        all_features_dict[region_idx].append(region_feat.unsqueeze(0))

                node_features = []
                for region_idx in range(len(all_features_dict)):
                    seq_feat = torch.cat(all_features_dict[region_idx], dim=0)
                    node_features.append(seq_feat.unsqueeze(0))

                if not node_features: continue
                x_seq = torch.cat(node_features, dim=0)


                fact_pred, _, _, _, _, _, _, _ = gcn_model(x_seq=x_seq, vgae_model=vgae_model)

                loss = criterion_mse(fact_pred.squeeze(), labels)
                val_loss += loss.item()
                val_preds.extend(fact_pred.squeeze().cpu().numpy().flatten())
                val_labels.extend(labels.squeeze().cpu().numpy().flatten())

        val_loss_avg = val_loss / len(val_loader) if len(val_loader) > 0 else 0
        val_mae = mean_absolute_error(val_labels, val_preds) if val_labels else 0
        val_rmse = np.sqrt(mean_squared_error(val_labels, val_preds)) if val_labels else 0

        if rank == 0:
            print(f"\nEpoch {epoch + 1} | Train Loss: {train_loss:.4f}, MAE: {train_mae:.4f}, RMSE: {train_rmse:.4f} | "
                  f"Val Loss: {val_loss_avg:.4f}, MAE: {val_mae:.4f}, RMSE: {val_rmse:.4f}")
            
            with open(Config.LOG_CSV_PATH, 'a', newline='') as csvfile:
                writer = csv.writer(csvfile)
                writer.writerow([epoch + 1, train_loss, train_mae, train_rmse, val_loss_avg, val_mae, val_rmse])
                
            if val_mae < best_mae:
                best_mae = val_mae
                torch.save(net_model.module.state_dict(), os.path.join(Config.CHECKPOINT_DIR, 'best_modelNet.pth'))
                torch.save(gcn_model.module.state_dict(), os.path.join(Config.CHECKPOINT_DIR, 'best_gcn_model.pth'))
                torch.save(region_transformer_model.state_dict(), os.path.join(Config.CHECKPOINT_DIR, 'best_RT_model.pth'))
                print(f"Saved model at epoch {epoch + 1} with MAE: {best_mae:.4f}")

            if val_mae <= Config.FREEZE_MAE_THRESHOLD and not is_frozen:
                is_frozen = True
                print(f"\nMAE <= {Config.FREEZE_MAE_THRESHOLD}. Frozen all parameters except the GCN final layer and scorer.")
                for param in net_model.parameters(): param.requires_grad = False
                for param in region_transformer_model.parameters(): param.requires_grad = False

                trainable_params = []
                for name, param in gcn_model.module.named_parameters():
                    if 'lin_final' in name or 'score_predictor' in name:
                        param.requires_grad = True
                        trainable_params.append(param)
                    else:
                        param.requires_grad = False

                optimizer = getattr(optim, Config.OPTIMIZER_NAME)(trainable_params, lr=Config.LR * Config.FINE_TUNE_LR_RATIO)
                scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, Config.SCHEDULER_T0, Config.SCHEDULER_T_MULT)

            if (epoch + 1) % 10 == 0:
                print(f"Saving checkpoint at epoch {epoch + 1}.")
                checkpoint = {
                    'epoch': epoch,
                    'net_model_state_dict': net_model.module.state_dict(),
                    'gcn_model_state_dict': gcn_model.module.state_dict(),
                    'region_transformer_model_state_dict': region_transformer_model.module.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'best_mae': best_mae,
                    'is_frozen': is_frozen
                }
                torch.save(checkpoint, Config.CHECKPOINT_PATH)

        scheduler.step()
    cleanup()

def main():
    df = pd.read_csv(Config.DATA_CSV_PATH)
    image_path_list = df['path'].values
    label_list = df['label'].values

    idx = Config.TRAIN_SPLIT_INDEX
    train_image_path_list = image_path_list[:idx]
    train_label_list = label_list[:idx]
    val_image_path_list = image_path_list[idx:]
    val_label_list = label_list[idx:]

    world_size = torch.cuda.device_count()
    print(f"Number of GPUs: {world_size}")
    mp.spawn(train, args=(world_size, df, train_image_path_list, train_label_list, val_image_path_list, val_label_list),
             nprocs=world_size, join=True)

if __name__ == "__main__":
    main()
