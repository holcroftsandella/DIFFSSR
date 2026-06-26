# DIFFSSR: Stereo Image Super-resolution Using Differential Transformer

> In the field of computer vision, the task of stereo image super-resolution (StereoSR) has garnered significant attention due to its potential applications in augmented reality, virtual reality, and autonomous driving. Traditional Transformer-based models, while powerful, often suffer from attention noise, leading to suboptimal reconstruction issues in super-resolved images. This paper introduces DIFFSSR, a novel neural network architecture designed to address these challenges. We introduce the Diff Cross Attention Block (DCAB) and the Sliding Stereo Cross-Attention Module (SSCAM) to enhance feature integration and mitigate the impact of attention noise. The DCAB differentiates between relevant and irrelevant context, amplifying attention to important features and canceling out noise. The SSCAM, with its sliding window mechanism and disparity-based attention, adapts to local variations in stereo images, preserving details, and addressing the performance degradation due to misalignment of horizontal epipolar lines in stereo images. Extensive experiments on benchmark datasets demonstrate that DIFFSSR outperforms state-of-the-art methods, including NAFSSR and SwinFIRSSR, in terms of both quantitative metrics and visual quality. 

## Architecture

<img src="assets/DIFFSSR.png" style="zoom:60%;" />

## Acknowledgement
This project is mainly based on [SwinFIR](https://github.com/Zdafeng/SwinFIR). So, you can use SwinFIR framework to train DIFFSSR.

**This is not an official implementation.**

## Environment
- [PyTorch >= 1.7](https://pytorch.org/)
- [BasicSR == 1.3.5](https://github.com/XPixelGroup/BasicSR/blob/master/INSTALL.md) 


### Installation
Install Pytorch first.
Then,
```
pip install -r requirements.txt
python setup.py develop
```


## How To Train
- Refer to `./options/train` for the configuration file of the model to train.
- Preparation of training data can refer to [NAFSSR](https://github.com/megvii-research/NAFNet/blob/main/docs/StereoSR.md) (**When training, you have to set the input resolution as 96 X 32!!!**).
- The training command is like
```
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python -m torch.distributed.launch --nproc_per_node=8 --master_port=4321 swinfir/train.py -opt options/train/DIFFSSR/train_DIFFSSR_SSRx2_scratch.yml --launcher pytorch
```

The training logs and weights will be saved in the `./experiments` folder.

## How To Inference
**Stereo Image Super Resolution**

``` 
python inference/inference_diffssr.py
```


## How To Test
```sh
python swinfir/test.py -opt options/test/DIFFSSR/DIFFSSR_SSRx2.yml
python swinfir/test.py -opt options/test/DIFFSSR/DIFFSSR_SSRx4.yml
```

Run [evaluation.m](https://github.com/YingqianWang/iPASSR/blob/main/evaluation.m) to calculate PSNR and SSIM scores.



## Results

|                Method                | Scale | KITTI 2012 | KITTI 2015 | Middlebury | Flickr 1024 |
| :----------------------------------: | :---: | :--------: | :--------: | :--------: | :---------: |
|               NAFSSR-L               |  X2   |   31.60    |   31.25    |   35.88    |    29.68    |
|              SwinFIRSSR              |  X2   |   31.79    |   31.45    |   36.52    |    30.14    |
|   DIFFSSR (Original Paper Results)   |  X2   |   31.84    |   31.47    |   36.65    |    30.27    |
| **DIFFSSR (Our Reproduced Results)** |  X2   | **31.85**  | **31.50**  | **36.71**  |  **30.32**  |
|               NAFSSR-L               |  X4   |   27.12    |   26.96    |   30.30    |    24.17    |
|              SwinFIRSSR              |  X4   |   27.16    |   26.89    |   30.44    |    24.30    |
|   DIFFSSR (Original Paper Results)   |  X4   |   27.25    |   26.98    |   30.64    |    24.40    |
| **DIFFSSR (Our Reproduced Results)** |  X4   | **27.26**  | **26.98**  | **30.65**  |  **24.47**  |
