# Simpsons Classification — Copilot instructions

Purpose: AI agents achieve immediate productivity — train/evaluate models, produce submission CSVs, and extend architectures.

## Architecture Overview

**Data Flow:**
```
data/train/<class>/*.jpg → SimpsonsDataset → DataLoader 
  → Model (MaxVit/ResNet) → CrossEntropyLoss → Optimizer → Checkpoint
  → Trainer.test(use_tta=bool) → result/submission.csv
```

**Key Components:**
- `src/model.py` — `SimpsonsClassifier(num_classes, path_pretrained_weights)` wraps `models.maxvit_t`; replaces final head via `self.model.classifier[-1]` (MaxVit) or `self.model.fc` (ResNet). Handles weight loading with `"model."` prefix stripping.
- `src/dataset.py` — `SimpsonsDataset` (training) and `SimpsonsTestDataset` (test); both use `Image.open(...).convert('RGB')` + transforms. `class_to_idx` is authoritative for label mapping.
- `src/train.py` — `Trainer(model, classes, loaders, criterion, optimizer, scheduler, device)` orchestrates train/validate/test; integrates wandb logging, early stopping (patience), and **optional Test-Time Augmentation (TTA)**.
- `src/transforms.py` — Defines `transform` (training, with random augmentations) and `test_transform` (inference, minimal). Includes custom noise classes: `AddGaussianNoise`, `AddSaltPepperNoise`, `AddSpeckleNoise`. **NEW:** `MultiAugmentWithOriginal` (1 original + N augmented versions per image).

## Project Conventions

**Model Architecture:**
- MaxVit classifier head: `self.model.classifier[-1] = nn.Sequential(nn.LayerNorm(...), nn.Dropout(0.2), nn.Linear(..., num_classes))`
- ResNet classifier head: `self.model.fc = nn.Linear(self.model.fc.in_features, num_classes)`
- Weight loading strips `"model."` prefix if present (entire model state_dict saved, not just submodule).

**Dataset & Classes:**
- Folder names under `data/train/` define class order; `dataset.class_to_idx` is canonical.
- Class names are full names in snake_case (e.g., `homer_simpson`, `marge_simpson`).
- Test IDs parsed from filenames: `img_id = int(filename.split('.')[0])`.

**Transforms:**
- Always pass `transform=` kwarg to dataset constructors.
- Training: use `transform` (includes RandomHorizontalFlip, RandomRotation, ColorJitter, noise).
- Inference: use `test_transform` (minimal, no random ops).
- TTA: pass same image through model N times (Dropout + random ops create variations).

**Trainer Flow:**
- `train(num_epochs, val_every_n_epochs=5, patience=10)` — logs train_loss, train_accuracy, val_loss, val_accuracy, learning_rate to wandb.
- `validate()` → returns (val_loss, val_accuracy); early stopping on val_loss.
- `test(use_tta=False, num_tta=5)` — writes `../result/submission.csv` with header `id,character`. TTA averages N forward passes.

## Commands & Workflows

**Standard training + testing:**
```bash
export CUDA_VISIBLE_DEVICES=6
cd src
python train.py  # Trains 100 epochs, saves checkpoints, tests with TTA
```

**With TTA enabled/disabled (modify `train.py` main):**
```python
trainer.test(use_tta=True, num_tta=5)   # Avg 5 forward passes per image
trainer.test(use_tta=False)              # Single forward pass
```

**Load and evaluate checkpoint:**
```python
model = SimpsonsClassifier(num_classes=50, path_pretrained_weights='../models/simpsons_classifier_best.pth')
model.to(device)
trainer.validate()  # or trainer.test()
```

## Critical Implementation Details

**Import & DataLoader:**
- Import `transform`, `test_transform` from `transforms.py` (NOT `MultiAugmentWithOriginal` unless intentional).
- Use `num_workers=8` (not 64) on dev machines; 64 reserved for cluster.
- Batch size: 32 (training), 32 (validation), 1 (test for per-image TTA).

**Weight Loading:**
```python
state_dict = torch.load(path)
if any(k.startswith("model.") for k in state_dict.keys()):
    state_dict = {k.replace("model.", ""): v for k, v in state_dict.items() if k.startswith("model.")}
self.model.load_state_dict(state_dict)  # strict=False if extra keys allowed
```

**Submission CSV:**
- Always created at `../result/submission.csv`.
- Rows sorted by numeric image ID; format: `id,character` (no quotes).
- Predictions mapped: `character_name = list(self.classes.keys())[pred_idx]`.

## Gotchas & Debugging

- **Transform error (PIL vs Tensor):** Ensure `T.ToPILImage()` is NOT in final transform chain for training (DataLoader needs tensors).
- **Key mismatch on load:** If `load_state_dict` fails, check if checkpoint saved as full model state_dict (keys have `"model."` prefix).
- **TTA overhead:** `num_tta=5` multiplies inference time 5x; balance accuracy gains vs. latency.
- **Wandb login:** Run `wandb login` before first `python train.py` (or set `WANDB_API_KEY` env var).
- **Early stopping patience:** Default 10 epochs; increase if validation oscillates.

## Files to modify when extending

- **New model:** Update `src/model.py` `SimpsonsClassifier.__init__`, ensure `load_pretrained_weights` handles your checkpoint format.
- **New augmentations:** Add to `transform` in `src/transforms.py`.
- **Different input size:** Update `T.Resize((224, 224))` in transforms; retrain from scratch.
- **Hyperparameter tuning:** Modify `main` in `src/train.py` (lr, batch_size, patience, num_tta).

## External Dependencies

`torch`, `torchvision` (MaxVit_T, ResNet50, etc.), `PIL`, `wandb`, `tqdm`, `numpy`.