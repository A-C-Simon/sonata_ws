# CloudDiffusion: Diffusion-Based Scene Completion in the Point Cloud Domain

**IEEE SMC 2026** · [Paper (IEEE Xplore)](https://doi.org/10.1109/SMC63593.2026.11788196) · [arXiv:2606.16048](https://arxiv.org/abs/2606.16048) · [Model weights (Hugging Face)](https://huggingface.co/businesslion/clouddiffusion)

Chidera Agbasiere\*, Mikhail Sannikov\*, Faith Ogunwoye, Erik Shaikhiev, Alex Kozinov, Ilya Mikhalchuk, Iana Zhura, Dzmitry Tsetserukou
<br><sub>\* equal contribution</sub>

CloudDiffusion completes dense 3D scenes from sparse LiDAR point clouds on SemanticKITTI with three independent components:

1. **Multi-token Gaussian VAE.** Cross-attention pooling gives stable scene-scale LiDAR compression: squared Chamfer distance 0.120 ± 0.026 m² over 50 validation frames, 7.1 M parameters, 1.6 ms per frame.
2. **Anchor-based ICP ground-truth refinement.** Removing odometry drift from the training supervision lowers the diffusion teacher's squared Chamfer distance about 16× on sequence 08 (0.396 → 0.024 m²) with no model change.
3. **Single-step diffusion teacher in coordinate space.** One x₀ step at 209 ms per frame, 23–98× faster than LiDiff (20.6 s) and ScoreLiDAR (4.7 s) on the same RTX 4090.

## Repository layout

| Path | Contents |
|---|---|
| `sonata-workspace/` | All code: models, training, evaluation, ground-truth pipeline |
| `sonata-workspace/training/train_point_vae_v3.py`, `sonata-workspace/evaluate_vae_v3.py` | Multi-token VAE: training and evaluation |
| `sonata-workspace/training/train_diffusion.py`, `sonata-workspace/models/diffusion_module.py` | Diffusion teacher |
| `sonata-workspace/data/map_from_scans_boost_v2.py`, `sonata-workspace/data/MAP_FROM_SCANS_BOOST_V2_RUNBOOK.md` | Drift-reduced ground-truth build |
| `sonata-workspace/run_latency_benchmark.py`, `sonata-workspace/results/apr17_morning/latency_benchmark.json` | Latency benchmark and the measured result |
| `dataset/SemanticKITTI/` | Expected data folder (see its README) |
| `ml-depth-pro/` | Git submodule: [apple/ml-depth-pro](https://github.com/apple/ml-depth-pro), under its own licence |

`sonata-workspace/README.md` is the original development guide. Some scripts still contain machine-specific absolute paths; adjust them to your setup.

## License

Code: MIT, see [LICENSE](LICENSE). The `ml-depth-pro/` submodule keeps its own licence. The model weights on Hugging Face are also MIT.

## Citation

```bibtex
@inproceedings{agbasiere2026clouddiffusion,
  title     = {CloudDiffusion: Diffusion-Based Scene Completion in the Point Cloud Domain},
  author    = {Agbasiere, Chidera and Sannikov, Mikhail and Ogunwoye, Faith and Shaikhiev, Erik and Kozinov, Alex and Mikhalchuk, Ilya and Zhura, Iana and Tsetserukou, Dzmitry},
  booktitle = {2026 IEEE International Conference on Systems, Man, and Cybernetics (SMC)},
  pages     = {2761--2766},
  year      = {2026},
  doi       = {10.1109/SMC63593.2026.11788196}
}
```
