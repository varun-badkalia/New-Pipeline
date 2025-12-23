import os
import time
import argparse
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np

# ------------------------------
# Imports from your repo
# ------------------------------
from datasets.broker_crowd_dataset import BrokerCrowdDataset, crowd_collate
from utils.new_loss import SAAIBrokerLoss

from datasets.broker_crowd_dataset import BrokerCrowdDataset, crowd_collate
from models.crowd_counter import SAAICrowdCounter

# ------------------------------
# Training arguments
# ------------------------------

import logging
import os

def setup_logger(save_dir, log_name="train.log"):
    os.makedirs(save_dir, exist_ok=True)
    logger = logging.getLogger(log_name)
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")

    # File handler
    file_handler = logging.FileHandler(os.path.join(save_dir, log_name))
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    return logger




def get_args():
    parser = argparse.ArgumentParser(description="Enhanced SAAI Training with SSIM + Regional Losses")
    parser.add_argument("--data-path", type=str, required=True)
    parser.add_argument("--save-dir", type=str, default="./checkpoints_enhanced")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--w-ssim", type=float, default=0.5)
    parser.add_argument("--w-regional", type=float, default=0.1)
    parser.add_argument("--crop-size", type=int, default=384)
    parser.add_argument("--downsample-ratio", type=int, default=8)
    parser.add_argument("--use-cuda", action="store_true", default=True)
    return parser.parse_args()

# ------------------------------
# Validation helper
# ------------------------------
def validate(model, val_loader, device):
    model.eval()
    mae, mse = 0.0, 0.0
    with torch.no_grad():
        for rgb, t, _, gt_count, name in val_loader:
            rgb, t = rgb.to(device), t.to(device)
            pred_density = model(rgb, t)
            pred_count = pred_density.sum().item()
            mae += abs(pred_count - gt_count)
            mse += (pred_count - gt_count) ** 2

    mae /= len(val_loader)
    rmse = np.sqrt(mse / len(val_loader))
    model.train()
    return mae, rmse

# ------------------------------
# Main training function
# ------------------------------
def main():
    args = get_args()
    os.makedirs(args.save_dir, exist_ok=True)
    logger = setup_logger(args.save_dir, log_name="train.log")

    device = torch.device("cuda" if torch.cuda.is_available() and args.use_cuda else "cpu")

    # ------------------------------
    # Dataset setup
    # ------------------------------
    logger.info("📂 Preparing datasets...")
    train_set = BrokerCrowdDataset(
        root_path=os.path.join(args.data_path, "train"),
        crop_size=args.crop_size,
        downsample_ratio=args.downsample_ratio,
        method="train",
        enable_gt_density=True
    )

    val_set = BrokerCrowdDataset(
        root_path=os.path.join(args.data_path, "val"),
        crop_size=args.crop_size,
        downsample_ratio=args.downsample_ratio,
        method="val",
        enable_gt_density=False
    )

    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True,
        num_workers=4, collate_fn=crowd_collate, drop_last=True
    )

    val_loader = DataLoader(
        val_set, batch_size=1, shuffle=False,
        num_workers=2, collate_fn=crowd_collate
    )

    logger.info(f"Train samples: {len(train_set)} | Val samples: {len(val_set)}")

    # ------------------------------
    # Model setup
    # ------------------------------
    model = SAAICrowdCounter(backbone_name='vgg16', pretrained=True).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # ------------------------------
    # Enhanced Loss setup
    # ------------------------------
    criterion = SAAIBrokerLoss(
        alpha=0.1,
        beta=1.0,
        gamma=1.0,
        w_ssim=args.w_ssim,
        w_regional=args.w_regional
    )

    logger.info("✅ Using enhanced loss: SSIM + Regional + Count balancing")

    # ------------------------------
    # Training loop
    # ------------------------------
    best_mae = float("inf")
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        model.train()
        running_losses = {
            "total": 0.0, "density": 0.0, "domain": 0.0,
            "count": 0.0, "ssim": 0.0, "regional": 0.0
        }

        epoch_pbar = tqdm(train_loader, desc=f"Epoch {epoch:3d}/{args.epochs}", ncols=100)
        for batch in epoch_pbar:
            rgb, t, keypoints_list, targets, st_sizes, gt_density = batch
            rgb, t, gt_density = rgb.to(device), t.to(device), gt_density.to(device)

            optimizer.zero_grad()
            pred_density, domain_pred_rgb, domain_pred_thermal = model(rgb, t)
        
            total_loss, loss_dict = criterion(pred_density, gt_density, keypoints_list, domain_pred_rgb, domain_pred_thermal)

            total_loss.backward()
            optimizer.step()

            for k in running_losses.keys():
                running_losses[k] += loss_dict[k]

            epoch_pbar.set_postfix({
                "Total": f"{loss_dict['total']:.3f}",
                "MAE": f"{loss_dict['count']:.2f}",
                "SSIM": f"{loss_dict['ssim']:.3f}"
            })

        # ------------------------------
        # Logging epoch summary
        # ------------------------------
        n_batches = len(train_loader)
        for k in running_losses:
            running_losses[k] /= n_batches

        mae_train, rmse_train = running_losses["count"], np.sqrt(running_losses["count"] ** 2)

        logger.info(f"📊 Epoch {epoch:3d}/{args.epochs} - Time: {time.time() - epoch_start:.1f}s")
        logger.info(f"🔥 Losses: {running_losses}")
        logger.info(f"📈 Train MAE: {mae_train:.2f} | RMSE: {rmse_train:.2f}")

        # ------------------------------
        # Validation
        # ------------------------------
        if epoch % 1 == 0:
            val_mae, val_rmse = validate(model, val_loader, device)
            logger.info(f"🔍 Val MAE: {val_mae:.2f} | Val RMSE: {val_rmse:.2f}")
            if val_mae < best_mae:
                best_mae = val_mae
                torch.save(model.state_dict(), os.path.join(args.save_dir, "best_model.pth"))
                logger.info("💾 Best model updated!")

    logger.info("✅ Training completed successfully!")

# ------------------------------
# Entry point
# ------------------------------
if __name__ == "__main__":
    main()
