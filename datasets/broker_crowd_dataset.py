import cv2
from PIL import Image
from networkx import sigma
import torch.utils.data as data
import os
from glob import glob
import torch
import torchvision.transforms.functional as F
from torchvision import transforms
import random
import numpy as np
from scipy.ndimage import gaussian_filter


def random_crop(im_h, im_w, crop_h, crop_w):
    res_h = im_h - crop_h
    res_w = im_w - crop_w
    i = random.randint(0, res_h)
    j = random.randint(0, res_w)
    return i, j, crop_h, crop_w


def cal_innner_area(c_left, c_up, c_right, c_down, bbox):
    inner_left = np.maximum(c_left, bbox[:, 0])
    inner_up = np.maximum(c_up, bbox[:, 1])
    inner_right = np.minimum(c_right, bbox[:, 2])
    inner_down = np.minimum(c_down, bbox[:, 3])
    inner_area = np.maximum(inner_right - inner_left, 0.0) * np.maximum(inner_down - inner_up, 0.0)
    return inner_area


class BrokerCrowdDataset(data.Dataset):
    def __init__(self, root_path, crop_size, downsample_ratio, method, enable_gt_density=True):
        self.root_path = root_path
        self.rgbt_list = sorted(glob(os.path.join(self.root_path, '*.png')))
        
        if method not in ['train', 'val', 'test']:
            raise Exception("Method not implemented")
        
        self.method = method
        self.c_size = crop_size
        self.d_ratio = downsample_ratio
        self.enable_gt_density = enable_gt_density  # NEW: Enable GT density map generation

        self.rgb_trans = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        self.t_trans = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

    def __len__(self):
        return len(self.rgbt_list)

    def generate_density_map(self, keypoints, img_shape, sigma=15):
        """
        Generate Gaussian density map from keypoints for SSIM + Regional losses
        Args:
            keypoints: numpy array of keypoint coordinates [[x, y], ...]
            img_shape: (height, width) of the image
            sigma: Gaussian kernel standard deviation
        Returns:
            torch.FloatTensor: density map [1, H, W]
        """
        h, w = img_shape
        density_map = np.zeros((h, w), dtype=np.float32)
        
        if len(keypoints) == 0:
            return torch.FloatTensor(density_map).unsqueeze(0)
        
        # Create point-wise density map
        for point in keypoints:
            x, y = int(np.clip(point[0], 0, w-1)), int(np.clip(point[1], 0, h-1))
            density_map[y, x] = 1.0
        
        # # Apply Gaussian smoothing for SSIM loss
        if sigma > 0:
            density_map = gaussian_filter(density_map, sigma=sigma)



       # person_count = len(keypoints)
        # # Apply Gaussian smoothing for SSIM loss
   

        #✅ Normalize so that sum of density ≈ number of people
        person_count = len(keypoints)
        if person_count > 0:
            total = density_map.sum()
            if total > 0:
                density_map *= (person_count / total)

            #✅ Debug print to check correctness (optional)

           # print(f"Density sum: {density_map.sum():.2f}, Person count: {person_count}")




        return torch.FloatTensor(density_map).unsqueeze(0)  # [1, H, W]

                
        # return torch.FloatTensor(density_map).unsqueeze(0)  # [1, H, W]

    def __getitem__(self, item):
        rgbt_path = self.rgbt_list[item]
        rgb_path = rgbt_path.replace('RGBT.png', 'RGB.jpg')
        t_path = rgbt_path.replace('RGBT.png', 'T.jpg')
        gd_path = rgbt_path.replace('RGBT.png', 'GT.npy')
        
        rgb = Image.open(rgb_path).convert('RGB')
        t = Image.open(t_path).convert('RGB')

        if self.method == 'train':
            keypoints = np.load(gd_path)
            return self.train_transform(rgb, t, keypoints)
        else:
            keypoints = np.load(gd_path)
            rgb = self.rgb_trans(rgb)
            t = self.t_trans(t)
            name = os.path.basename(rgbt_path).split('.')[0]
            return rgb, t, None, len(keypoints), name

    def train_transform(self, rgb, t, keypoints):
        wd, ht = rgb.size
        st_size = min(wd, ht)
        effective_crop_size = min(self.c_size, st_size)
        
        assert len(keypoints) > 0
        
        i, j, h, w = random_crop(ht, wd, effective_crop_size, effective_crop_size)
        rgb = F.crop(rgb, i, j, h, w)
        t = F.crop(t, i, j, h, w)

        # Store original keypoints for GT density map generation
        original_keypoints = keypoints.copy()

        # Bayesian Loss processing (existing logic)
        nearest_dis = np.clip(keypoints[:, 2], 4.0, 128.0)
        points_left_up = keypoints[:, :2] - nearest_dis[:, None] / 2.0
        points_right_down = keypoints[:, :2] + nearest_dis[:, None] / 2.0
        bbox = np.concatenate((points_left_up, points_right_down), axis=1)
        inner_area = cal_innner_area(j, i, j + w, i + h, bbox)
        origin_area = nearest_dis * nearest_dis
        ratio = np.clip(1.0 * inner_area / origin_area, 0.0, 1.0)
        mask = (ratio >= 0.3)

        target = ratio[mask]
        keypoints = keypoints[mask]
        
        if len(keypoints) == 0:
            keypoints = np.array([[w/2, h/2]], dtype=np.float32)
            target = np.array([0.5], dtype=np.float32)
        else:
            keypoints = keypoints[:, :2] - [j, i]

        # NEW: Generate GT density map for SSIM + Regional losses
        gt_density = None
        if self.enable_gt_density:
            # Create density map from ALL original keypoints in crop region
            original_in_crop = []
            for point in original_keypoints:
                x, y = point[0], point[1]
                if j <= x < j + w and i <= y < i + h:
                    original_in_crop.append([x - j, y - i])  # Adjust to crop coordinates
            
            if len(original_in_crop) == 0:
                # If no keypoints in crop, create empty density map
                gt_density = torch.zeros(1, h, w, dtype=torch.float32)
            else:
                original_in_crop = np.array(original_in_crop)
                gt_density = self.generate_density_map(original_in_crop, (h, w), sigma=8)
        
        # Random flip (apply to both keypoints and density map)
        if random.random() > 0.5:
            rgb = F.hflip(rgb)
            t = F.hflip(t)
            keypoints[:, 0] = w - keypoints[:, 0]
            
            # Flip GT density map if it exists
            if gt_density is not None:
                gt_density = torch.flip(gt_density, dims=[2])  # Flip along width dimension

        rgb = self.rgb_trans(rgb)
        t = self.t_trans(t)
        
        # Return with or without GT density based on enable_gt_density flag
        if self.enable_gt_density and gt_density is not None:
            return rgb, t, torch.from_numpy(keypoints.copy()).float(), torch.from_numpy(target.copy()).float(), st_size, gt_density
        else:
            return rgb, t, torch.from_numpy(keypoints.copy()).float(), torch.from_numpy(target.copy()).float(), st_size


def crowd_collate(batch):
    """Enhanced collate function to handle GT density maps"""
    
    # Check if batch contains GT density maps (training with enhanced losses)
    has_gt_density = len(batch[0]) == 6 and not isinstance(batch[0][4], str)
    
    if has_gt_density:
        # Training batch with GT density maps
        rgb_list, t_list, keypoints_list, targets_list, st_sizes, gt_density_list = [], [], [], [], [], []
        
        for rgb, t, keypoints, target, st_size, gt_density in batch:
            rgb_list.append(rgb)
            t_list.append(t)
            keypoints_list.append(keypoints)
            targets_list.append(target)
            st_sizes.append(st_size)
            gt_density_list.append(gt_density)
        
        rgb = torch.stack(rgb_list, 0)
        t = torch.stack(t_list, 0)
        gt_density_batch = torch.stack(gt_density_list, 0)
        st_sizes = torch.tensor(st_sizes, dtype=torch.float)
        
        return rgb, t, keypoints_list, targets_list, st_sizes, gt_density_batch
    
    elif len(batch[0]) == 5 and isinstance(batch[0][4], str):
        # Validation batch
        rgb, t, target, count, name = batch[0]
        return rgb.unsqueeze(0), t.unsqueeze(0), None, count, name
    
    else:
        # Training batch without GT density maps (original format)
        rgb_list, t_list, keypoints_list, targets_list, st_sizes = [], [], [], [], []
        
        for rgb, t, keypoints, target, st_size in batch:
            rgb_list.append(rgb)
            t_list.append(t)
            keypoints_list.append(keypoints)
            targets_list.append(target)
            st_sizes.append(st_size)
        
        rgb = torch.stack(rgb_list, 0)
        t = torch.stack(t_list, 0)
        st_sizes = torch.tensor(st_sizes, dtype=torch.float)
        
        return rgb, t, keypoints_list, targets_list, st_sizes
