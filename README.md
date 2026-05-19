# U-Net 从零训练：Oxford-IIIT Pet 图像分割

本项目完成任务 3：从零搭建 U-Net，并在 Oxford-IIIT Pet 的三分类 trimap 分割标注上训练，比较 Cross-Entropy Loss、Dice Loss、Cross-Entropy + Dice Loss 三种损失配置。

## 1. 环境安装

```bash
conda create -n unet_pet python=3.10 -y
conda activate unet_pet
pip install -r requirements.txt
```
## 2. 训练三种损失函数并可视化
对比并可视化：
```bash
python src/compare_losses.py --epochs 30 --batch-size 8 --img-size 128 --base-channels 32 --logger swanlab --tracking-project unet-pet-segmentation
```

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


