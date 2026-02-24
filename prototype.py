import numpy as np
import cv2
import os
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader, WeightedRandomSampler
import torch.optim as optim
from tqdm import tqdm
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ─────────────────────────────────────────
# CONFIGURATION — change DATA_DIR to your path
# ─────────────────────────────────────────
DATA_DIR   = r'C:\Users\Susritha\OneDrive\Desktop\deep learning cs\dataset\chest_xray'
EPOCHS     = 3
BATCH_SIZE = 16
LR         = 1e-4
DROPOUT    = 0.3
MC_PASSES  = 50
THRESHOLD  = 0.15

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"✅ Using device: {device}")

# ─────────────────────────────────────────
# FIX 1 — AUGMENTATION FOR TRAINING
# (helps model learn real features, not shortcuts)
# ─────────────────────────────────────────
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# ─────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────
train_data = ImageFolder(os.path.join(DATA_DIR, 'train'), transform=train_transform)
test_data  = ImageFolder(os.path.join(DATA_DIR, 'test'),  transform=test_transform)

print(f"✅ Classes: {train_data.classes}")
print(f"✅ Train samples: {len(train_data)}")
print(f"✅ Test  samples: {len(test_data)}")

# Count how many of each class
class_counts = [0, 0]
for _, label in train_data:
    class_counts[label] += 1
print(f"✅ Normal: {class_counts[0]} | Pneumonia: {class_counts[1]}")

# ─────────────────────────────────────────
# FIX 2 — WEIGHTED SAMPLER
# (makes model see equal Normal and Pneumonia during training)
# ─────────────────────────────────────────
class_weights_sampler = [1.0 / class_counts[label] for _, label in train_data]
sampler = WeightedRandomSampler(
    weights=class_weights_sampler,
    num_samples=len(train_data),
    replacement=True
)

train_loader = DataLoader(train_data, batch_size=BATCH_SIZE,
                          sampler=sampler, num_workers=0)
test_loader  = DataLoader(test_data,  batch_size=BATCH_SIZE,
                          shuffle=False, num_workers=0)

# ─────────────────────────────────────────
# MODEL
# ─────────────────────────────────────────
class UncertaintyModel(nn.Module):
    def __init__(self, dropout_rate=0.3):
        super().__init__()
        densenet      = models.densenet121(weights='DEFAULT')
        self.features = densenet.features
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(1024, 256),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(256, 2)
        )
    def forward(self, x):
        return self.classifier(self.features(x))

model = UncertaintyModel(DROPOUT).to(device)
print("✅ Model ready!")

# ─────────────────────────────────────────
# FIX 3 — BALANCED LOSS WEIGHTS
# (gives Normal class much more importance)
# ─────────────────────────────────────────
total   = class_counts[0] + class_counts[1]
w_normal    = total / (2.0 * class_counts[0])
w_pneumonia = total / (2.0 * class_counts[1])
print(f"✅ Loss weights — Normal: {w_normal:.2f} | Pneumonia: {w_pneumonia:.2f}")

criterion = nn.CrossEntropyLoss(
    weight=torch.tensor([w_normal, w_pneumonia]).to(device)
)
optimizer = optim.Adam(model.parameters(), lr=LR)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.7)

# ─────────────────────────────────────────
# TRAINING
# ─────────────────────────────────────────
print(f"\n🚀 Starting Training ({EPOCHS} epochs)...")

for epoch in range(EPOCHS):
    model.train()
    correct, total_samples, running_loss = 0, 0, 0

    for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss    = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        correct      += (outputs.argmax(1) == labels).sum().item()
        total_samples += labels.size(0)

    avg_loss = running_loss / len(train_loader)
    accuracy = correct / total_samples
    print(f"  Epoch {epoch+1}: Loss={avg_loss:.4f}  Acc={accuracy:.2%}")
    scheduler.step()

torch.save(model.state_dict(), 'uncertainty_model.pth')
print("✅ Model saved!")

# ─────────────────────────────────────────
# MONTE CARLO DROPOUT PREDICTION
# ─────────────────────────────────────────
def monte_carlo_predict(model, image_tensor, n_passes=MC_PASSES):
    model.train()   # keeps dropout ON
    predictions = []
    with torch.no_grad():
        for _ in range(n_passes):
            out  = model(image_tensor.unsqueeze(0).to(device))
            prob = torch.softmax(out, dim=1)
            predictions.append(prob.cpu().numpy())
    predictions     = np.array(predictions)
    mean_pred       = predictions.mean(axis=0)[0]
    uncertainty     = predictions.std(axis=0)[0]
    predicted_class = mean_pred.argmax()
    confidence      = float(mean_pred.max())
    uncertainty_score = float(uncertainty[predicted_class])
    return {
        'predicted_class': predicted_class,
        'class_name':      train_data.classes[predicted_class],
        'confidence':      confidence,
        'uncertainty':     uncertainty_score,
        'needs_review':    uncertainty_score > THRESHOLD,
    }

# ─────────────────────────────────────────
# GRAD-CAM
# ─────────────────────────────────────────
class GradCAM:
    def __init__(self, model):
        self.model       = model
        self.gradients   = None
        self.activations = None
        model.features.denseblock4.register_forward_hook(self._save_activation)
        model.features.denseblock4.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, image_tensor, class_idx=None):
        self.model.train()
        img = image_tensor.unsqueeze(0).to(device)
        img.requires_grad_(True)
        output = self.model(img)
        if class_idx is None:
            class_idx = output.argmax(dim=1).item()
        self.model.zero_grad()
        output[0, class_idx].backward()
        weights = self.gradients.mean(dim=[2, 3], keepdim=True)
        cam     = (weights * self.activations).sum(dim=1, keepdim=True)
        cam     = torch.relu(cam).squeeze().cpu().numpy()
        cam     = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        cam     = cv2.resize(cam, (224, 224))
        return cam

gradcam = GradCAM(model)

# ─────────────────────────────────────────
# VISUALIZATION
# ─────────────────────────────────────────
def visualize_prediction(image_tensor, true_label, save_path=None):
    result = monte_carlo_predict(model, image_tensor)
    cam    = gradcam.generate(image_tensor,
                              class_idx=result['predicted_class'])

    img_display = image_tensor.permute(1, 2, 0).numpy()
    img_display = img_display * np.array([0.229, 0.224, 0.225]) \
                + np.array([0.485, 0.456, 0.406])
    img_display = np.clip(img_display, 0, 1)
    img_gray    = img_display.mean(axis=2)

    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB) / 255.0
    overlay = np.clip(0.6 * img_display + 0.4 * heatmap, 0, 1)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.patch.set_facecolor('#1a1a2e')

    # Panel 1 — Original
    axes[0].imshow(img_gray, cmap='gray')
    axes[0].set_title('Original X-Ray', color='white',
                       fontsize=13, fontweight='bold')
    axes[0].axis('off')

    # Panel 2 — Grad-CAM
    axes[1].imshow(overlay)
    axes[1].set_title('Grad-CAM: Where AI Looked', color='white',
                       fontsize=13, fontweight='bold')
    axes[1].axis('off')

    # Panel 3 — Dashboard
    color     = '#00ff88' if not result['needs_review'] else '#ff6b6b'
    true_name = train_data.classes[true_label]
    correct   = result['predicted_class'] == true_label

    axes[2].set_facecolor('#16213e')
    axes[2].axis('off')
    axes[2].text(0.5, 0.90, 'AI DIAGNOSIS',
                 ha='center', fontsize=14, color='#a0a0a0',
                 transform=axes[2].transAxes)
    axes[2].text(0.5, 0.75, result['class_name'],
                 ha='center', fontsize=22, color=color, fontweight='bold',
                 transform=axes[2].transAxes)
    axes[2].text(0.5, 0.62,
                 f"Confidence:  {result['confidence']:.1%}",
                 ha='center', fontsize=13, color='white',
                 transform=axes[2].transAxes)
    axes[2].text(0.5, 0.50,
                 f"Uncertainty: {result['uncertainty']:.4f}",
                 ha='center', fontsize=13, color='#ffd700',
                 transform=axes[2].transAxes)

    if result['needs_review']:
        axes[2].text(0.5, 0.34, '⚠️  RADIOLOGIST REVIEW\n     REQUIRED',
                     ha='center', fontsize=13, color='#ff6b6b',
                     fontweight='bold', transform=axes[2].transAxes,
                     bbox=dict(boxstyle='round',
                               facecolor='#3d0000', alpha=0.8))
    else:
        axes[2].text(0.5, 0.34, '✅  HIGH CONFIDENCE\n  AUTO-REPORT READY',
                     ha='center', fontsize=13, color='#00ff88',
                     fontweight='bold', transform=axes[2].transAxes,
                     bbox=dict(boxstyle='round',
                               facecolor='#003d00', alpha=0.8))

    axes[2].text(0.5, 0.18, f"Ground Truth: {true_name}",
                 ha='center', fontsize=11, color='#a0a0a0',
                 transform=axes[2].transAxes)
    axes[2].text(0.5, 0.08,
                 f"Prediction: {'✓ CORRECT' if correct else '✗ WRONG'}",
                 ha='center', fontsize=12, fontweight='bold',
                 color='#00ff88' if correct else '#ff4444',
                 transform=axes[2].transAxes)

    plt.suptitle('Uncertainty-Aware Medical AI — Chest X-Ray Analysis',
                 color='white', fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight',
                    facecolor='#1a1a2e')
        print(f"✅ Saved: {save_path}")
    plt.close()

# ─────────────────────────────────────────
# PICK SMART DEMO CASES
# (find one correct, one uncertain, one wrong)
# ─────────────────────────────────────────
print("\n🔍 Finding best demo cases...")

found_correct   = None
found_uncertain = None
found_wrong     = None

for i in range(min(200, len(test_data))):
    img, label = test_data[i]
    result = monte_carlo_predict(model, img, n_passes=20)
    correct = result['predicted_class'] == label

    if found_correct is None and correct and not result['needs_review']:
        found_correct = i
    if found_uncertain is None and result['needs_review']:
        found_uncertain = i
    if found_wrong is None and not correct:
        found_wrong = i

    if found_correct and found_uncertain and found_wrong:
        break

# fallback if not found
if found_correct   is None: found_correct   = 0
if found_uncertain is None: found_uncertain = 5
if found_wrong     is None: found_wrong     = 10

print(f"  Case A (Correct)   — index {found_correct}")
print(f"  Case B (Uncertain) — index {found_uncertain}")
print(f"  Case C (Wrong)     — index {found_wrong}")

print("\n🎨 Generating visualizations...")
img, label = test_data[found_correct]
visualize_prediction(img, label, save_path='demo_case_A.png')

img, label = test_data[found_uncertain]
visualize_prediction(img, label, save_path='demo_case_B.png')

img, label = test_data[found_wrong]
visualize_prediction(img, label, save_path='demo_case_C.png')

# ─────────────────────────────────────────
# EVALUATION
# ─────────────────────────────────────────
print("\n📊 Evaluating on test set...")

all_preds, all_labels = [], []
uncertain_and_wrong   = 0
uncertain_total       = 0
certain_wrong         = 0
count = 0
sample_limit = 150

for images, labels in test_loader:
    for img, label in zip(images, labels):
        if count >= sample_limit:
            break
        result   = monte_carlo_predict(model, img, n_passes=30)
        is_wrong = result['predicted_class'] != label.item()
        all_preds.append(result['confidence'])
        all_labels.append(label.item())
        if result['needs_review']:
            uncertain_total += 1
            if is_wrong:
                uncertain_and_wrong += 1
        else:
            if is_wrong:
                certain_wrong += 1
        count += 1
    if count >= sample_limit:
        break

total_wrong = certain_wrong + uncertain_and_wrong
coverage    = uncertain_and_wrong / total_wrong if total_wrong > 0 else 0

print("=" * 50)
print("        EVALUATION RESULTS")
print("=" * 50)
try:
    auc = roc_auc_score(all_labels, all_preds)
    print(f"AUC-ROC Score:         {auc:.4f}")
except Exception as e:
    print(f"AUC-ROC:               Could not compute ({e})")
print(f"Samples Evaluated:     {count}")
print(f"Uncertain Cases:       {uncertain_total} ({uncertain_total/count:.1%})")
print(f"Wrong but Flagged:     {uncertain_and_wrong}")
print(f"Wrong but NOT Flagged: {certain_wrong}")
print(f"Uncertainty Coverage:  {coverage:.1%}")
print()
print("→ Uncertainty Coverage = % of AI mistakes caught before reaching patients")
print("=" * 50)
print("\n✅ DONE! Check folder for demo_case_A.png, demo_case_B.png, demo_case_C.png")