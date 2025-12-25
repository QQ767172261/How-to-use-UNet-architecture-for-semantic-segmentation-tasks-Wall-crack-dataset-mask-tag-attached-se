
墙体裂缝数据集，mask标签，附语义分割代码，2000+张![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/796b489057994c6c8f6655c0f468bc81.jpeg)
墙体裂缝数据集，mask标签，附语义分割代码，2000+张
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/f8e78e98e14349059c8e95861f0bd2df.jpeg)

沥青路面裂缝，大坝裂缝都可以用这套数据集![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/56adf593a2174953b3df585037d2dc7c.jpeg)
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/36a8eea4aec349dbaa45b766748455be.jpeg)
使用提供的墙体裂缝数据集（包含2000+张图像和语义分割掩码标签）来训练一个深度学习模型。我们将使用U-Net架构来进行语义分割任务。以下是完整的步骤和代码示例。

### 项目结构

```
wall_crack_segmentation/
├── main.py
├── train.py
├── evaluate.py
├── infer.py
├── visualize.py
├── datasets/
│   ├── wall_cracks/
│   │   ├── images/
│   │   ├── masks/
│   │   ├── train.txt
│   │   └── val.txt
├── best_wall_crack_model.pth
├── requirements.txt
└── config.yaml
```

### 文件内容

#### requirements.txt
```plaintext
opencv-python==4.5.3.56
torch==2.0.0+cu117
matplotlib
numpy
pandas
albumentations
scikit-image
```

#### config.yaml
```yaml
data:
  train: ./datasets/wall_cracks/images/train
  val: ./datasets/wall_cracks/images/val
  mask_train: ./datasets/wall_cracks/masks/train
  mask_val: ./datasets/wall_cracks/masks/val

model:
  name: unet
  input_channels: 3
  num_classes: 1

training:
  epochs: 50
  batch_size: 8
  learning_rate: 0.001
  imgsz: 256
```

### 数据准备

1. **划分数据集**:
    将你的图像和掩码文件分别放入 `datasets/wall_cracks/images` 和 `datasets/wall_cracks/masks` 目录中。
    使用脚本划分数据集为训练集和验证集，并生成 `train.txt` 和 `val.txt` 文件。

    示例脚本 `split_dataset.py`:
    ```python
    import os
    import random

    def split_dataset(image_dir, mask_dir, output_dir, train_ratio=0.8):
        images = [f for f in os.listdir(image_dir) if f.endswith(('.bmp', '.jpg', '.jpeg', '.png'))]
        num_train = int(len(images) * train_ratio)
        train_images = images[:num_train]
        val_images = images[num_train:]
        
        if not os.path.exists(os.path.join(output_dir, 'images')):
            os.makedirs(os.path.join(output_dir, 'images'))
        if not os.path.exists(os.path.join(output_dir, 'masks')):
            os.makedirs(os.path.join(output_dir, 'masks'))
        if not os.path.exists(os.path.join(output_dir, 'images/train')):
            os.makedirs(os.path.join(output_dir, 'images/train'))
        if not os.path.exists(os.path.join(output_dir, 'images/val')):
            os.makedirs(os.path.join(output_dir, 'images/val'))
        if not os.path.exists(os.path.join(output_dir, 'masks/train')):
            os.makedirs(os.path.join(output_dir, 'masks/train'))
        if not os.path.exists(os.path.join(output_dir, 'masks/val')):
            os.makedirs(os.path.join(output_dir, 'masks/val'))

        with open(os.path.join(output_dir, 'train.txt'), 'w') as train_f:
            with open(os.path.join(output_dir, 'val.txt'), 'w') as val_f:
                for img_name in train_images:
                    src_img_path = os.path.join(image_dir, img_name)
                    dst_img_path = os.path.join(output_dir, 'images/train', img_name)
                    shutil.copy(src_img_path, dst_img_path)
                    train_f.write(dst_img_path + '\n')
                    
                    mask_name = img_name.replace('.bmp', '_mask.png').replace('.jpg', '_mask.png').replace('.jpeg', '_mask.png').replace('.png', '_mask.png')
                    src_mask_path = os.path.join(mask_dir, mask_name)
                    dst_mask_path = os.path.join(output_dir, 'masks/train', mask_name)
                    shutil.copy(src_mask_path, dst_mask_path)
                    train_f.write(dst_mask_path + '\n')
                
                for img_name in val_images:
                    src_img_path = os.path.join(image_dir, img_name)
                    dst_img_path = os.path.join(output_dir, 'images/val', img_name)
                    shutil.copy(src_img_path, dst_img_path)
                    val_f.write(dst_img_path + '\n')
                    
                    mask_name = img_name.replace('.bmp', '_mask.png').replace('.jpg', '_mask.png').replace('.jpeg', '_mask.png').replace('.png', '_mask.png')
                    src_mask_path = os.path.join(mask_dir, mask_name)
                    dst_mask_path = os.path.join(output_dir, 'masks/val', mask_name)
                    shutil.copy(src_mask_path, dst_mask_path)
                    val_f.write(dst_mask_path + '\n')

    # 示例用法
    image_dir = './datasets/wall_cracks/images'
    mask_dir = './datasets/wall_cracks/masks'
    output_dir = './datasets/wall_cracks'
    split_dataset(image_dir, mask_dir, output_dir)
    ```

2. **运行数据集划分脚本**:
    ```bash
    python split_dataset.py
    ```

### U-Net 模型定义

#### model.py
```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class UNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1):
        super(UNet, self).__init__()
        
        def CBR(in_channels, out_channels, kernel_size=3, stride=1, padding=1):
            return nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            )
        
        # Down sampling
        self.enc1_1 = CBR(in_channels, 64)
        self.enc1_2 = CBR(64, 64)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.enc2_1 = CBR(64, 128)
        self.enc2_2 = CBR(128, 128)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.enc3_1 = CBR(128, 256)
        self.enc3_2 = CBR(256, 256)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.enc4_1 = CBR(256, 512)
        self.enc4_2 = CBR(512, 512)
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.enc5_1 = CBR(512, 1024)

        # Up sampling
        self.upconv4 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.dec4_1 = CBR(1024, 512)
        self.dec4_2 = CBR(512, 512)

        self.upconv3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec3_1 = CBR(512, 256)
        self.dec3_2 = CBR(256, 256)

        self.upconv2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec2_1 = CBR(256, 128)
        self.dec2_2 = CBR(128, 128)

        self.upconv1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec1_1 = CBR(128, 64)
        self.dec1_2 = CBR(64, 64)

        self.final_conv = nn.Conv2d(64, out_channels, kernel_size=1)

    def forward(self, x):
        enc1_1 = self.enc1_1(x)
        enc1_2 = self.enc1_2(enc1_1)
        pool1 = self.pool1(enc1_2)

        enc2_1 = self.enc2_1(pool1)
        enc2_2 = self.enc2_2(enc2_1)
        pool2 = self.pool2(enc2_2)

        enc3_1 = self.enc3_1(pool2)
        enc3_2 = self.enc3_2(enc3_1)
        pool3 = self.pool3(enc3_2)

        enc4_1 = self.enc4_1(pool3)
        enc4_2 = self.enc4_2(enc4_1)
        pool4 = self.pool4(enc4_2)

        enc5_1 = self.enc5_1(pool4)

        upconv4 = self.upconv4(enc5_1)
        cat4 = torch.cat([upconv4, enc4_2], dim=1)
        dec4_1 = self.dec4_1(cat4)
        dec4_2 = self.dec4_2(dec4_1)

        upconv3 = self.upconv3(dec4_2)
        cat3 = torch.cat([upconv3, enc3_2], dim=1)
        dec3_1 = self.dec3_1(cat3)
        dec3_2 = self.dec3_2(dec3_1)

        upconv2 = self.upconv2(dec3_2)
        cat2 = torch.cat([upconv2, enc2_2], dim=1)
        dec2_1 = self.dec2_1(cat2)
        dec2_2 = self.dec2_2(dec2_1)

        upconv1 = self.upconv1(dec2_2)
        cat1 = torch.cat([upconv1, enc1_2], dim=1)
        dec1_1 = self.dec1_1(cat1)
        dec1_2 = self.dec1_2(dec1_1)

        final_conv = self.final_conv(dec1_2)
        return final_conv
```

### 训练脚本

#### train.py
```python
import yaml
import os
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision.transforms import Compose, ToTensor, Resize, Normalize
from albumentations import *
from albumentations.pytorch import ToTensorV2
from dataset import WallCrackDataset
from model import UNet

# Load configuration
with open('config.yaml', 'r') as file:
    config = yaml.safe_load(file)

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Data augmentation and normalization
transform = Compose([
    Resize(config['training']['imgsz'], config['training']['imgsz']),
    HorizontalFlip(p=0.5),
    VerticalFlip(p=0.5),
    RandomRotate90(p=0.5),
    ShiftScaleRotate(shift_limit=0.0625, scale_limit=0.2, rotate_limit=45, p=0.2),
    IAAPerspective(p=0.5),
    CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), always_apply=False, p=0.5),
    RandomBrightnessContrast(brightness_limit=(-0.2, 0.2), contrast_limit=(-0.2, 0.2), p=0.5),
    Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ToTensorV2()
])

# Datasets and dataloaders
train_dataset = WallCrackDataset(config['data']['train'], config['data']['mask_train'], transform=transform)
val_dataset = WallCrackDataset(config['data']['val'], config['data']['mask_val'], transform=transform)

train_loader = DataLoader(train_dataset, batch_size=config['training']['batch_size'], shuffle=True, num_workers=4)
val_loader = DataLoader(val_dataset, batch_size=config['training']['batch_size'], shuffle=False, num_workers=4)

# Model
model = UNet(in_channels=config['model']['input_channels'], out_channels=config['model']['num_classes']).to(device)

# Loss function and optimizer
criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=config['training']['learning_rate'])

# Training loop
for epoch in range(config['training']['epochs']):
    model.train()
    running_loss = 0.0
    for inputs, masks in train_loader:
        inputs = inputs.to(device)
        masks = masks.float().unsqueeze(1).to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    print(f'Epoch [{epoch+1}/{config["training"]["epochs"]}], Train Loss: {running_loss/len(train_loader):.4f}')

    # Validation
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for inputs, masks in val_loader:
            inputs = inputs.to(device)
            masks = masks.float().unsqueeze(1).to(device)

            outputs = model(inputs)
            loss = criterion(outputs, masks)

            val_loss += loss.item()

    print(f'Epoch [{epoch+1}/{config["training"]["epochs"]}], Val Loss: {val_loss/len(val_loader):.4f}')

    # Save the model
    torch.save(model.state_dict(), 'best_wall_crack_model.pth')
```

### 数据集类

#### dataset.py
```python
import os
import numpy as np
from PIL import Image
from torch.utils.data import Dataset

class WallCrackDataset(Dataset):
    def __init__(self, image_dir, mask_dir, transform=None):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.images = os.listdir(image_dir)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = os.path.join(self.image_dir, self.images[idx])
        mask_path = os.path.join(self.mask_dir, self.images[idx].replace('.jpg', '_mask.png').replace('.jpeg', '_mask.png').replace('.png', '_mask.png').replace('.bmp', '_mask.png'))
        image = np.array(Image.open(img_path).convert("RGB"))
        mask = np.array(Image.open(mask_path).convert("L"), dtype=np.float32)

        if self.transform is not None:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']

        return image, mask
```

### 推理脚本

#### infer.py
```python
import yaml
import os
import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from torchvision.transforms import Compose, ToTensor, Resize, Normalize
from albumentations import *
from albumentations.pytorch import ToTensorV2
from dataset import WallCrackDataset
from model import UNet

# Load configuration
with open('config.yaml', 'r') as file:
    config = yaml.safe_load(file)

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Data augmentation and normalization
transform = Compose([
    Resize(config['training']['imgsz'], config['training']['imgsz']),
    Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ToTensorV2()
])

# Model
model = UNet(in_channels=config['model']['input_channels'], out_channels=config['model']['num_classes']).to(device)
model.load_state_dict(torch.load('best_wall_crack_model.pth'))
model.eval()

def detect_and_visualize(image_path):
    image = np.array(Image.open(image_path).convert("RGB"))
    original_image = image.copy()

    transformed = transform(image=image)
    image = transformed['image'].unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(image)
        pred_mask = torch.sigmoid(output)[0][0].cpu().numpy()

    pred_mask = (pred_mask > 0.5).astype(np.uint8) * 255

    # Visualize
    fig, ax = plt.subplots(1, 2, figsize=(12, 6))
    ax[0].imshow(original_image)
    ax[0].set_title('Original Image')
    ax[0].axis('off')
    
    ax[1].imshow(pred_mask, cmap='gray')
    ax[1].set_title('Predicted Mask')
    ax[1].axis('off')

    plt.show()

if __name__ == "__main__":
    image_path = 'path/to/your/image.jpg'  # 替换为你的图像路径
    detect_and_visualize(image_path)
```

### 可视化脚本

#### visualize.py
```python
import yaml
import os
import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
import random
from torchvision.transforms import Compose, ToTensor, Resize, Normalize
from albumentations import *
from albumentations.pytorch import ToTensorV2
from dataset import WallCrackDataset
from model import UNet

# Load configuration
with open('config.yaml', 'r') as file:
    config = yaml.safe_load(file)

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Data augmentation and normalization
transform = Compose([
    Resize(config['training']['imgsz'], config['training']['imgsz']),
    Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ToTensorV2()
])

# Model
model = UNet(in_channels=config['model']['input_channels'], out_channels=config['model']['num_classes']).to(device)
model.load_state_dict(torch.load('best_wall_crack_model.pth'))
model.eval()

def visualize_dataset(dataset_path, num_samples=5):
    with open(dataset_path, 'r') as f:
        lines = f.readlines()
    
    sample_paths = random.sample(lines, num_samples)
    
    for path in sample_paths:
        path = path.strip()
        image = np.array(Image.open(path).convert("RGB"))
        original_image = image.copy()

        transformed = transform(image=image)
        image = transformed['image'].unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(image)
            pred_mask = torch.sigmoid(output)[0][0].cpu().numpy()

        pred_mask = (pred_mask > 0.5).astype(np.uint8) * 255

        # Visualize
        fig, ax = plt.subplots(1, 2, figsize=(12, 6))
        ax[0].imshow(original_image)
        ax[0].set_title('Original Image')
        ax[0].axis('off')
        
        ax[1].imshow(pred_mask, cmap='gray')
        ax[1].set_title('Predicted Mask')
        ax[1].axis('off')

        plt.show()

if __name__ == "__main__":
    dataset_path = 'datasets/wall_cracks/images/val.txt'  # 替换为你的验证集路径
    visualize_dataset(dataset_path)
```

### 运行步骤总结

1. **克隆项目仓库（如果有的话）**:
    ```bash
    git clone https://github.com/yourusername/wall_crack_segmentation.git
    cd wall_crack_segmentation
    ```

2. **安装依赖项**:
    ```bash
    conda create --name wall_crack_env python=3.8
    conda activate wall_crack_env
    pip install -r requirements.txt
    ```

3. **准备数据集**:
    - 将你的墙体裂缝图像放入 `datasets/wall_cracks/images` 目录。
    - 将对应的语义分割掩码文件放入 `datasets/wall_cracks/masks` 目录。
    - 使用脚本划分数据集为训练集和验证集，并生成 `train.txt` 和 `val.txt` 文件。

    示例脚本 `split_dataset.py` 已经提供在上面。

    运行数据集划分脚本:
    ```bash
    python split_dataset.py
    ```

4. **训练模型**:
    ```bash
    python train.py
    ```

5. **运行推理**:
    ```bash
    python infer.py
    ```

6. **可视化数据集**:
    ```bash
    python visualize.py
    ```

### 操作界面

- **选择图片进行检测**: 修改 `infer.py` 中的 `image_path` 变量指向你要检测的图片路径，然后运行 `python infer.py`。
- **批量检测**: 在 `visualize.py` 中设置 `dataset_path` 为你想要可视化的数据集路径，然后运行 `python visualize.py`。

### 详细解释

#### requirements.txt
列出项目所需的所有Python包及其版本。

#### config.yaml
配置数据集路径、模型参数和训练参数。

#### split_dataset.py
将数据集划分为训练集和验证集，并生成相应的文本文件。

#### model.py
定义了一个简单的U-Net模型用于语义分割任务。

#### train.py
加载数据集并训练U-Net模型。训练完成后保存最佳模型权重。

#### dataset.py
自定义数据集类，负责加载图像和掩码，并应用数据增强。

#### infer.py
对单张图像进行预测并可视化检测结果。

#### visualize.py
对数据集中的一些样本进行预测并可视化检测结果。

希望这些详细的信息和代码能够帮助你顺利实施和优化你的墙体裂缝检测系统
