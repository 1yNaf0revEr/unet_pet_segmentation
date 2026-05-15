# U-Net 从零训练：Oxford-IIIT Pet 图像分割

本项目完成任务 3：从零搭建 U-Net，并在 Oxford-IIIT Pet 的三分类 trimap 分割标注上训练，比较 Cross-Entropy Loss、Dice Loss、Cross-Entropy + Dice Loss 三种损失配置。

## 1. 环境安装

```bash
conda create -n unet_pet python=3.10 -y
conda activate unet_pet
pip install -r requirements.txt
```

## 2. 训练三种损失函数并可视化

```bash
python src/compare_losses.py --epochs 30 --batch-size 8 --img-size 128 --base-channels 32 --logger swanlab --tracking-project unet-pet-segmentation
```
本地可视化：

本地绘制训练曲线
```bash
python src/plot_results.py --output-dir outputs/ce_dice
```

本地测试集测试
```bash
python src/evaluate.py --checkpoint outputs/ce_dice/best_model.pt --data-root ./data
```

## 3. 可视化预测结果

```bash
python src/visualize.py --checkpoint outputs/compare/ce_dice/best_model.pt --data-root ./data --save-dir outputs/vis --num-samples 12
```

每张图从左到右分别是：原图、真实 mask、预测 mask。

## 4. 模型结构说明

本项目没有使用任何预训练权重。模型为手写 U-Net，结构为编码器、瓶颈层、解码器和输出层。

编码器部分使用 `DoubleConv + MaxPool`，逐步降低空间尺寸并增加通道数。瓶颈层位于网络最深处，用来提取高层语义特征。解码器部分使用转置卷积上采样，并通过 skip connection 拼接同尺度的编码器特征，使模型同时利用语义信息和边缘细节。最后使用 `1x1 Conv` 输出三类像素 logits。

类别含义如下：

```text
0: pet
1: border
2: background
```

## 8. 损失函数说明

Cross-Entropy Loss 对每个像素做三分类监督，形式为：

```math
L_{CE}=-\sum_i \log p_{i,y_i}
```

Dice Loss 直接优化预测区域与真实区域的重叠程度：

```math
L_{Dice}=1-\frac{1}{C}\sum_{c=1}^{C}\frac{2\sum_i p_{i,c}g_{i,c}+\epsilon}{\sum_i p_{i,c}+\sum_i g_{i,c}+\epsilon}
```

组合损失为：

```math
L=L_{CE}+L_{Dice}
```

## 9. 建议报告结论写法

通常可以这样分析：CE Loss 收敛稳定，对像素分类较直接，但在类别不平衡时容易偏向大面积类别。Dice Loss 更关注区域重叠，对分割边界和小区域更敏感，但单独使用时训练初期可能不如 CE 稳定。组合损失同时利用 CE 的逐像素分类约束和 Dice 的区域重叠约束，通常能取得更均衡的 mIoU 与 Dice 表现。

## SwanLab / W&B 可视化记录

本项目已在训练脚本中加入可选实验记录功能，默认不启用。启用后会把每个 epoch 的训练指标上传到 SwanLab 或 W&B，包括：

- train/loss
- train/pixel_acc
- train/mIoU
- train/mean_dice
- val/loss
- val/pixel_acc
- val/mIoU
- val/mean_dice
- lr
- test/loss
- test/pixel_acc
- test/mIoU
- test/mean_dice

