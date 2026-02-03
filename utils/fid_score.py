"""
FID (Fréchet Inception Distance) Score Calculation
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as transforms
from scipy.linalg import sqrtm
import numpy as np
import warnings

warnings.filterwarnings("ignore", category=UserWarning)


class InceptionFeatureExtractor(nn.Module):
    """预训练Inception网络特征提取器"""
    def __init__(self):
        super(InceptionFeatureExtractor, self).__init__()
        try:
            # 尝试使用新API加载预训练Inception v3
            try:
                from torchvision.models import Inception_V3_Weights
                inception = models.inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1, transform_input=False)
            except (ImportError, AttributeError):
                # 回退到旧API
                inception = models.inception_v3(pretrained=True, transform_input=False)
            
            inception.eval()
            
            # 精确截取到最后的卷积层（避免池化和分类层）
            # Inception v3结构：conv → mixed_7c → avgpool → dropout → fc
            # 我们只要到mixed_7c（最后的卷积特征层）
            inception_features = nn.Sequential(
                inception.Conv2d_1a_3x3,
                inception.Conv2d_2a_3x3, 
                inception.Conv2d_2b_3x3,
                inception.maxpool1,
                inception.Conv2d_3b_1x1,
                inception.Conv2d_4a_3x3,
                inception.maxpool2,
                inception.Mixed_5b,
                inception.Mixed_5c,
                inception.Mixed_5d,
                inception.Mixed_6a,
                inception.Mixed_6b,
                inception.Mixed_6c,
                inception.Mixed_6d,
                inception.Mixed_6e,
                inception.Mixed_7a,
                inception.Mixed_7b,
                inception.Mixed_7c,  # 最后的卷积层，输出[N, 2048, 8, 8]
                nn.AdaptiveAvgPool2d((1, 1))  # 手动添加全局平均池化
            )
            self.inception = inception_features
            
            # 冻结参数
            for param in self.inception.parameters():
                param.requires_grad = False
                
            self.available = True
            
        except Exception as e:
            print(f"⚠️  Failed to load Inception model: {e}")
            print("⚠️  FID calculation will be disabled (using dummy extractor)")
            self.inception = None
            self.available = False
    
    def forward(self, x):
        """
        提取Inception特征
        Args:
            x: [N, 3, 299, 299] - 需要resize到299x299
        Returns:
            features: [N, 2048] - Inception特征
        """
        if not self.available:
            # 返回随机特征作为fallback
            return torch.randn(x.shape[0], 2048, device=x.device)
        
        # Inception v3需要299x299输入
        if x.shape[-1] != 299:
            x = F.interpolate(x, size=(299, 299), mode='bilinear', align_corners=False)
        
        # 确保输入范围[-1, 1]
        if x.min() >= 0:  # [0, 1] -> [-1, 1]
            x = x * 2.0 - 1.0
        
        features = self.inception(x)
        return features.squeeze(-1).squeeze(-1)  # [N, 2048]


def calculate_frechet_distance(mu1, sigma1, mu2, sigma2, eps=1e-6):
    """
    计算两个高斯分布之间的Fréchet距离
    
    Args:
        mu1, mu2: 均值向量 [d]
        sigma1, sigma2: 协方差矩阵 [d, d]
        eps: 数值稳定性参数
        
    Returns:
        fid: Fréchet距离
    """
    mu1 = np.atleast_1d(mu1)
    mu2 = np.atleast_1d(mu2)
    
    sigma1 = np.atleast_2d(sigma1)
    sigma2 = np.atleast_2d(sigma2)
    
    assert mu1.shape == mu2.shape, f"Mean vectors have different lengths: {mu1.shape} vs {mu2.shape}"
    assert sigma1.shape == sigma2.shape, f"Covariance matrices have different shapes: {sigma1.shape} vs {sigma2.shape}"
    
    diff = mu1 - mu2
    
    # 计算协方差矩阵的乘积平方根
    covmean, _ = sqrtm(sigma1.dot(sigma2), disp=False)
    
    # 数值稳定性检查
    if not np.isfinite(covmean).all():
        msg = f"FID calculation produces singular product; adding {eps} to diagonal of cov estimates"
        print(f"Warning: {msg}")
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = sqrtm((sigma1 + offset).dot(sigma2 + offset))
    
    # 处理复数结果
    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            np.max(np.diagonal(covmean).imag)
            raise ValueError("Imaginary component {}".format(np.max(np.diagonal(covmean).imag)))
        covmean = covmean.real
    
    tr_covmean = np.trace(covmean)
    
    return (diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * tr_covmean)


def compute_fid_score(real_images, reconstructed_images, device='cuda', batch_size=50):
    """
    计算真实图像和重构图像之间的FID分数
    
    Args:
        real_images: 真实图像张量 [N, C, H, W], 范围[0, 1]
        reconstructed_images: 重构图像张量 [N, C, H, W], 范围[0, 1] 
        device: 计算设备
        batch_size: 批处理大小（避免显存不足）
        
    Returns:
        fid_score: FID分数（越低越好）
    """
    if real_images.shape[0] != reconstructed_images.shape[0]:
        min_samples = min(real_images.shape[0], reconstructed_images.shape[0])
        real_images = real_images[:min_samples]
        reconstructed_images = reconstructed_images[:min_samples]
        print(f"Warning: Sample count mismatch, using {min_samples} samples for FID")
    
    if real_images.shape[0] < 10:
        print(f"Warning: Too few samples ({real_images.shape[0]}) for reliable FID, need at least 50-100")
        return float('nan')
    
    # 初始化特征提取器
    feature_extractor = InceptionFeatureExtractor().to(device)
    feature_extractor.eval()
    
    # 检查是否可用
    if not feature_extractor.available:
        print("⚠️  Inception model not available, skipping FID calculation")
        return float('nan')
    
    def extract_features(images):
        """批量提取特征避免显存不足"""
        all_features = []
        with torch.no_grad():
            for i in range(0, images.shape[0], batch_size):
                batch = images[i:i+batch_size].to(device)
                # 确保是RGB格式
                if batch.shape[1] == 1:  # 灰度图转RGB
                    batch = batch.repeat(1, 3, 1, 1)
                elif batch.shape[1] != 3:
                    raise ValueError(f"Unsupported channel count: {batch.shape[1]}")
                
                features = feature_extractor(batch)
                all_features.append(features.cpu())
        return torch.cat(all_features, dim=0)
    
    # 提取特征
    print("Extracting features from real images...")
    real_features = extract_features(real_images)
    print("Extracting features from reconstructed images...")
    recon_features = extract_features(reconstructed_images)
    
    # 转换为numpy并计算统计量
    real_features = real_features.numpy()
    recon_features = recon_features.numpy()
    
    # 计算均值和协方差
    mu1 = np.mean(real_features, axis=0)
    sigma1 = np.cov(real_features, rowvar=False)
    
    mu2 = np.mean(recon_features, axis=0)
    sigma2 = np.cov(recon_features, rowvar=False)
    
    # 计算FID
    fid_score = calculate_frechet_distance(mu1, sigma1, mu2, sigma2)
    
    return fid_score


def accumulate_images_for_fid(real_batch, recon_batch, image_buffer, max_images=1000):
    """
    累积图像用于FID计算
    
    Args:
        real_batch, recon_batch: 当前batch的图像 [N, C, H, W]
        image_buffer: {'real': [], 'recon': []} 图像缓存
        max_images: 最大累积图像数
        
    Returns:
        image_buffer: 更新后的缓存
    """
    if 'real' not in image_buffer:
        image_buffer['real'] = []
        image_buffer['recon'] = []
    
    # 累积图像（限制总数避免内存不足）
    current_count = len(image_buffer['real']) * (image_buffer['real'][0].shape[0] if image_buffer['real'] else 0)
    
    if current_count < max_images:
        image_buffer['real'].append(real_batch.cpu())
        image_buffer['recon'].append(recon_batch.cpu())
    
    return image_buffer


def compute_fid_from_buffer(image_buffer, device='cuda'):
    """
    从累积的图像缓存计算FID
    
    Args:
        image_buffer: {'real': [tensor1, tensor2, ...], 'recon': [...]}
        device: 计算设备
        
    Returns:
        fid_score: FID分数
    """
    if not image_buffer['real']:
        return float('nan')
    
    # 合并所有batch
    real_images = torch.cat(image_buffer['real'], dim=0)
    recon_images = torch.cat(image_buffer['recon'], dim=0)
    
    print(f"Computing FID with {real_images.shape[0]} image pairs...")
    
    # 计算FID
    fid_score = compute_fid_score(real_images, recon_images, device)
    
    return fid_score


# 使用示例
if __name__ == "__main__":
    # 测试FID计算
    real = torch.randn(10, 3, 32, 32)  # 模拟真实图像
    recon = real + 0.1 * torch.randn_like(real)  # 模拟重构图像
    
    fid = compute_fid_score(real, recon)
    print(f"Test FID score: {fid:.2f}")