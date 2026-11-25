# MADiF-Net

Location-aware class-discriminative multimodal fusion for semantic segmentation in remote sensing images



| Module | Stage | Role |
|---|---|---|
| **CSGA**: Cross-modal Statistics-Guided Adaptation | encoder | At layers 6, 12, 18 and 24, each modality selects among three frequency bands of its prior and three dilated views of its own features, guided by local band statistics of both modalities. At layers 12 and 18, a joint gate weights the features written from the other modality. |
| **CCDF**: Class-Context Difference Fusion | fusion | Aggregates class contexts over the spatial relations of both modalities. For each candidate class it subtracts the weighted context of the competing classes, then updates the fused stride-32 feature. |
| **CGFD**: Class-Guided Fine-scale Discrimination | discrimination | Aligns the deep features of each modality with its stride-4 prior and matches the resulting pixel embedding with class-mode queries built from the CCDF class condition. |



## Repository layout

```
madifnet/
  backbone.py   frozen DINOv3 encoder shared by both modalities, with CSGA inserted after selected layers
  csga.py       CSGA
  ccdf.py       CCDF
  cgfd.py       CGFD
```

## Installation

```bash
conda env create -f conda.yaml
conda activate madifnet
# or: pip install -r requirements.txt

git clone https://github.com/facebookresearch/dinov3.git third_party/dinov3
```

Request the DINOv3 ViT-L/16 SAT-493M weights from the [DINOv3 repository](https://github.com/facebookresearch/dinov3) and keep the original file name, `weights/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth`: the `-eadcf0ff` suffix selects the satellite variant of the backbone.


## Acknowledgements

The backbone is [DINOv3](https://github.com/facebookresearch/dinov3). The scale adapter and linear head follow MM-DINO.

## License

The code is released under the MIT License. The DINOv3 code and weights are subject to the DINOv3 License.
