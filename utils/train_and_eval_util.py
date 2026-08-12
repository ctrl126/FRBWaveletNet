import os

import random
import time
import numpy as np
import torch
import torch.nn as nn
from matplotlib import pyplot as plt
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, confusion_matrix, roc_curve
from torch import optim
from tqdm import tqdm
import seaborn as sns
import torch.nn.functional as F
import copy

# device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def train_model(model, train_loader, val_loader,
                num_epochs=120,
                lr=4e-3,
                weight_decay=0.05,
                warmup_epochs=10,
                save_dir='/workspace/train_model',
                device=None,
                optimizer=None,
                use_focal_loss=False,
                model_ema=False,
                model_name='no',
                use_mixup=False,
                mixup_alpha=0.2,
                **kwargs
                ):

    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = model.to(device)

    os.makedirs(save_dir, exist_ok=True)

    checkpoint_filename = f'{model_name}_frb_best.pth'

    print(f"Training the {model_name} model")

    # Loss function
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1).to(device)
    print("Use Cross Entropy Loss")


    if optimizer is None:
        optimizer = optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
            betas=(0.9, 0.999),
            eps=1e-8
        )
    else:
        pass

    # Learning rate scheduler
    total_steps = num_epochs * len(train_loader)
    warmup_steps = warmup_epochs * len(train_loader)

    def lr_lambda(step):
        if warmup_epochs > 0 and step < warmup_steps:
            return (step + 1) / warmup_steps
        else:
            step_rel = step - warmup_steps
            denom = max(1, total_steps - warmup_steps)
            progress = step_rel / denom
            return 0.5 * (1 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # EMA
    if model_ema:
        from timm.utils import ModelEmaV3
        ema = ModelEmaV3(model, decay=0.9999)
        print("Use EMA")
    else:
        ema = None

    train_losses, val_losses = [], []
    train_accs, val_accs = [], []
    best_val_acc = 0.0
    best_model_state = None
    start_time = time.time()

    print(f"\nStart Training - Total {num_epochs} epochs")
    print(f"Training Settings:")
    print(f"\tBatch Size: {train_loader.batch_size}")
    print(f"\tLearning Rate: {lr}")
    print(f"\tWeight Decay: {weight_decay}")
    print(f"\tWarmup epochs: {warmup_epochs}")
    print(f"\tOptimizer: AdamW")
    print(f"\tScheduler: Linear Warmup + Cosine Annealing")

    for epoch in range(num_epochs):
        epoch_start_time = time.time()
        print(f"\n{'=' * 20} Epoch [{epoch + 1}/{num_epochs}] {'=' * 20}")

        # Training phase
        model.train()
        train_loss = 0
        train_correct, train_total = 0, 0

        train_pbar = tqdm(train_loader, desc=f"Training Epoch {epoch + 1}/{num_epochs}")
        for batch_idx, (images, labels) in enumerate(train_pbar):
            images, labels = images.to(device), labels.to(device)

            # Mixup
            if use_mixup and epoch < (num_epochs - 5):
                lam = np.random.beta(mixup_alpha, mixup_alpha)

                index = torch.randperm(images.size(0)).to(device)

                mixed_images = lam * images + (1 - lam) * images[index]

                labels_a, labels_b = labels, labels[index]

                outputs = model(mixed_images)

                loss = lam * criterion(outputs, labels_a) + (1 - lam) * criterion(outputs, labels_b)
            else:
                outputs = model(images)
                loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()
            scheduler.step()

            if ema:
                ema.update(model)

            train_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()

            current_lr = optimizer.param_groups[0]['lr']

            train_pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'acc': f"{100. * train_correct / train_total:.2f}%",
                'lr': f"{current_lr:.6f}"
            })

        train_loss /= len(train_loader)
        train_acc = 100 * train_correct / train_total
        train_losses.append(train_loss)
        train_accs.append(train_acc)

        # Validation phase
        eval_model = ema.module if ema is not None else model
        eval_model.eval()

        val_loss = 0
        val_correct, val_total = 0, 0

        with torch.no_grad():
            val_pbar = tqdm(val_loader, desc=f"Validation Epoch {epoch + 1}/{num_epochs}")
            for batch_idx, (images, labels) in enumerate(val_pbar):
                images, labels = images.to(device), labels.to(device)

                outputs = eval_model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

                val_pbar.set_postfix({
                    'loss': f"{loss.item():.4f}",
                    'acc': f"{100. * val_correct / val_total:.2f}%"
                })

        val_loss /= len(val_loader)
        val_acc = 100 * val_correct / val_total
        val_losses.append(val_loss)
        val_accs.append(val_acc)

        current_lr = optimizer.param_groups[0]['lr']
        epoch_time = time.time() - epoch_start_time

        print(f"\nEpoch {epoch + 1} Result:")
        print(f"Training: Loss: {train_loss:.4f}, Accuracy: {train_acc:.2f}%")
        print(f"Validation: Loss: {val_loss:.4f}, Accuracy: {val_acc:.2f}%")
        print(f"Learning rate: {current_lr:.10f}")
        print(f"Time taken: {epoch_time:.2f} seconds")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            # best_model_state = (ema.module if ema else model).state_dict().copy()
            best_model_state = copy.deepcopy((ema.module if ema else model).state_dict())
            print(f"New best validation accuracy: {best_val_acc:.2f}%")

            torch.save({
                'epoch': epoch,
                'model_state_dict': best_model_state,
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_val_acc': best_val_acc,
                'val_loss': val_loss,
                'model_name': model_name,
                'train_config': {
                    'lr': lr,
                    'weight_decay': weight_decay,
                    'warmup_epochs': warmup_epochs,
                    'use_focal_loss': use_focal_loss,
                    'model_ema': ema is not None,
                }
            }, os.path.join(save_dir, checkpoint_filename))
        else:
            print(f"Verification accuracy has not improved. Best: {best_val_acc:.2f}%")

    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    total_time = time.time() - start_time
    print(f"\nTraining complete! Total time: {total_time / 60:.2f} minutes")
    print(f"Best validation accuracy: {best_val_acc:.2f}%")

    plot_training_curves(train_losses, val_losses, train_accs, val_accs, save_dir, model_name)

    return model


def plot_training_curves(train_losses, val_losses, train_accs, val_accs, save_dir, model_name):
    epochs = range(1, len(train_losses) + 1)

    plt.figure(figsize=(15, 5))

    # Loss curve
    plt.subplot(1, 3, 1)
    plt.plot(epochs, train_losses, 'b-', label='Training loss', linewidth=2)
    plt.plot(epochs, val_losses, 'r-', label='Validation loss', linewidth=2)
    plt.title('Training and Validation Loss', fontsize=14)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Accuracy curve
    plt.subplot(1, 3, 2)
    plt.plot(epochs, train_accs, 'b-', label='Training accuracy', linewidth=2)
    plt.plot(epochs, val_accs, 'r-', label='Validation accuracy', linewidth=2)
    plt.title('Training and Validation Accuracy', fontsize=14)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Accuracy (%)', fontsize=12)
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Verification accuracy trend
    plt.subplot(1, 3, 3)
    plt.plot(epochs, val_accs, 'g-', linewidth=2)
    plt.title('Validation Accuracy Trend', fontsize=14)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Accuracy (%)', fontsize=12)
    plt.grid(True, alpha=0.3)

    plt.tight_layout()

    try:
        plt.savefig(os.path.join(save_dir, f'{model_name}_frb_training_curves.png'), dpi=300, bbox_inches='tight')
        print("Training curves have been saved!")
    except Exception as e:
        print(f"Error saving training curve: {str(e)}")
    finally:
        plt.close()


def visualize_predictions(model, test_loader, device, save_dir, class_names, num_samples=10):
    model.eval()

    all_images, all_labels = next(iter(test_loader))

    num_samples = min(num_samples, len(all_images))
    indices = random.sample(range(len(all_images)), num_samples)

    images_to_show = all_images[indices].to(device)
    labels_to_show = all_labels[indices]

    with torch.no_grad():
        outputs = model(images_to_show)
        _, preds = torch.max(outputs, 1)

    plt.figure(figsize=(20, 5))
    for i in range(num_samples):
        ax = plt.subplot(1, num_samples, i + 1)

        img_tensor = images_to_show[i].cpu()
        if img_tensor.shape[0] == 1:
            img = img_tensor.squeeze(0).numpy()
            plt.imshow(img, cmap='gray')
        else:
            img = img_tensor.permute(1, 2, 0).numpy()
            img = np.clip(img, 0, 1)
            plt.imshow(img)

        true_label = class_names[labels_to_show[i]]
        pred_label = class_names[preds[i]]
        color = "green" if true_label == pred_label else "red"
        ax.set_title(f"True: {true_label}\nPred: {pred_label}", color=color, fontsize=10)
        ax.axis("off")

    plt.tight_layout()
    save_path = os.path.join(save_dir, 'final_prediction_samples.png')
    plt.savefig(save_path, dpi=150)
    print(f"\nPredicted samples have been saved to: {save_path}")
    plt.close()


def run_final_evaluation(model, test_loader, device, save_dir, class_names=['False', 'True']):
    model.eval()
    all_preds, all_labels, all_probs = [], [], []

    print("\n" + "=" * 60)
    print("Evaluation begins on the test set")
    print("=" * 60)

    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc=" Evaluation on Test Set"):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)

            probs = F.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs.data, 1)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    accuracy = np.mean(all_preds == all_labels) * 100
    precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average='binary', pos_label=1, zero_division=0)
    auc = roc_auc_score(all_labels, all_probs)
    cm = confusion_matrix(all_labels, all_preds)
    tn, fp, fn, tp = cm.ravel()

    print(f"Total number of test samples: {len(all_labels)}")
    print(f"True Positives (TP): {tp}")
    print(f"True Negatives (TN): {tn}")
    print(f"False Positives (FP): {fp}")
    print(f"False Negatives (FN): {fn}")
    print(f"Accuracy: {accuracy:.2f}%")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['non-frb', 'frb'], yticklabels=['non-frb', 'frb'], annot_kws={"size": 16})
    plt.title(' Confusion Matrix on Test Set', fontsize=16)
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    matrix_path = os.path.join(save_dir, 'final_confusion_matrix.png')
    plt.savefig(matrix_path)
    print(f"The confusion matrix has been saved to: {matrix_path}")
    plt.close()

    plt.figure(figsize=(8, 6))
    fpr, tpr, _ = roc_curve(all_labels, all_probs)
    plt.plot(fpr, tpr, label=f'AUC = {auc:.4f}', color='darkorange', lw=2)
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(' ROC Curve on Test Set')
    plt.legend(loc='lower right')
    plt.grid(alpha=0.3)
    roc_path = os.path.join(save_dir, 'final_roc_curve.png')
    plt.savefig(roc_path)
    print(f"ROC curve has been saved to: {roc_path}")
    plt.close()

    visualize_predictions(model, test_loader, device, save_dir, class_names)