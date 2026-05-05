"""
Paper MAF reimplementation.

Key corrections from OG code:
  1. Q=textual, K=visual, V=visual (paper Section 4.2)
  2. CLIP optionally fine-tuned (paper says fine-tuned)
  3. CLIP preprocessing used (handled by dataset_reimpl.py)
  4. Returns attention weights and features optionally
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, get_linear_schedule_with_warmup
from tqdm import tqdm
from sklearn.metrics import accuracy_score
import clip
import os
import numpy as np

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


class MultiheadAttention(nn.Module):
    def __init__(self, d_model, nhead, dropout=0.1):
        super().__init__()
        self.attention = nn.MultiheadAttention(d_model, nhead, dropout=dropout)

    def forward(self, query, key, value, mask=None):
        output, attn_weights = self.attention(query, key, value, attn_mask=mask)
        return output, attn_weights


class MAFReimpl(nn.Module):
    """
    Paper MAF model.

    Args:
        clip_model: CLIP's visual encoder
        num_classes: Number of output classes (5)
        num_heads: Number of attention heads (16)
        variant: 'full', 'no_vf', 'no_tf', 'no_vf_tf'
        finetune_clip: Whether to allow CLIP gradient flow
    """
    def __init__(self, clip_model, num_classes, num_heads,
                 variant='full', finetune_clip=True):
        super().__init__()
        self.variant = variant

        # Visual feature extractor (CLIP)
        self.clip = clip_model
        if not finetune_clip:
            for param in self.clip.parameters():
                param.requires_grad = False
        self.visual_linear = nn.Linear(512, 768)

        # Textual feature extractor (Bangla-BERT)
        self.bert = AutoModel.from_pretrained("sagorsarker/bangla-bert-base")

        # Multihead attention
        self.attention = MultiheadAttention(d_model=768, nhead=num_heads)

        # FC head: size depends on variant
        fc_input_size = 768  # attention output
        if variant in ['full', 'no_tf']:
            fc_input_size += 768  # VF
        if variant in ['full', 'no_vf']:
            fc_input_size += 768  # TF

        self.fc = nn.Sequential(
            nn.Linear(fc_input_size, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

    def forward(self, image_input, input_ids, attention_mask,
                return_attention=False, return_features=False):
        """
        Forward pass with proper Q/K/V assignment.
        Paper Section 4.2: "we generate Q from textual features and K and V from visual features"
        """
        # Visual features via CLIP
        image_features = self.clip(image_input)
        image_features = self.visual_linear(image_features)
        image_features = image_features.unsqueeze(1)
        # Replicate single CLS vector to match text sequence length
        image_features = F.adaptive_avg_pool1d(
            image_features.permute(0, 2, 1), 70
        ).permute(0, 2, 1)  # [B, 70, 768]

        # Textual features via BERT
        bert_outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        bert_output = bert_outputs.last_hidden_state  # [B, 70, 768]

        # PAPER-FAITHFUL: Q=textual, K=visual, V=visual
        attention_output, attn_weights = self.attention(
            query=bert_output.permute(1, 0, 2),       # Q = textual
            key=image_features.permute(1, 0, 2),       # K = visual
            value=image_features.permute(1, 0, 2),     # V = visual
            mask=None
        )
        attention_output = attention_output.permute(1, 0, 2)

        # Build fusion based on variant
        components = [attention_output]
        if self.variant in ['full', 'no_tf']:
            components.append(image_features)
        if self.variant in ['full', 'no_vf']:
            components.append(bert_output)

        fusion_input = torch.cat(components, dim=2)
        fused = fusion_input.mean(1)
        output = self.fc(fused)

        result = output
        extras = {}
        if return_attention:
            extras['attention_weights'] = attn_weights
        if return_features:
            extras['visual'] = image_features.mean(1)
            extras['textual'] = bert_output.mean(1)
            extras['fused'] = fused
        if extras:
            return result, extras
        return result


def calculate_accuracy(predictions, targets):
    predictions = torch.argmax(predictions, dim=1)
    correct = (predictions == targets).float()
    return correct.sum() / len(correct)


def train(train_loader, val_loader, path, heads, epochs, lr_rate,
          variant='full', finetune_clip=True, patience=5, min_delta=0.0):
    """Training function for reimplemented model. Returns (model, history)."""
    clip_model, _ = clip.load("ViT-B/32", device=device)
    clip_visual = clip_model.visual.float().to(device)

    model = MAFReimpl(clip_visual, num_classes=5, num_heads=heads,
                      variant=variant, finetune_clip=finetune_clip)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr_rate, weight_decay=0.01)

    num_training_steps = epochs * len(train_loader)
    lr_scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=0, num_training_steps=num_training_steps)

    best_val_accuracy = 0.0
    epochs_no_improve = 0
    history = {'train_loss': [], 'train_acc': [], 'val_acc': []}
    model_filename = f'maf_reimpl_{variant}.pth'

    print(f"Start Training MAF-Reimpl ({variant}) on MIMOSA")
    print("--------------------------------")
    print(f"Attention Heads#: {heads}")
    print(f"Epochs#: {epochs}")
    print(f"Learning Rate: {lr_rate}")
    print(f"Fine-tune CLIP: {finetune_clip}")
    print(f"Early Stopping Patience: {patience}")
    print("--------------------------------")

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        total_accuracy = 0

        with tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}", unit="batch") as t:
            for batch in t:
                images = batch['image'].to(device)
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['label'].to(device)

                optimizer.zero_grad()
                outputs = model(images, input_ids, attention_mask)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                total_accuracy += calculate_accuracy(outputs, labels).item()
                t.set_postfix(loss=total_loss/(t.n+1), acc=total_accuracy/(t.n+1))

        avg_train_loss = total_loss / len(train_loader)
        avg_train_acc = total_accuracy / len(train_loader)

        model.eval()
        val_labels_list, val_preds_list = [], []
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validation", unit="batch"):
                images = batch['image'].to(device)
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['label'].to(device)
                outputs = model(images, input_ids, attention_mask)
                preds = torch.argmax(outputs, dim=1).cpu().numpy()
                val_labels_list.extend(labels.cpu().numpy())
                val_preds_list.extend(preds)

        val_accuracy = accuracy_score(val_labels_list, val_preds_list)
        history['train_loss'].append(avg_train_loss)
        history['train_acc'].append(avg_train_acc)
        history['val_acc'].append(val_accuracy)

        print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_train_loss:.4f}, "
              f"Train Acc: {avg_train_acc*100:.2f}%, Val Acc: {val_accuracy*100:.2f}%")

        if val_accuracy > best_val_accuracy + min_delta:
            best_val_accuracy = val_accuracy
            epochs_no_improve = 0
            torch.save(model.state_dict(), os.path.join(path, model_filename))
            print("Model Saved.")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping triggered after {epoch+1} epochs (no improvement for {patience} epochs).")
                break

        lr_scheduler.step()

    print(f"Best Validation Accuracy: {best_val_accuracy*100:.2f}%")
    print("--------------------------------")
    return model, history


def evaluation(path, model, test_loader, variant='full'):
    """Evaluate and return labels, predictions, probabilities."""
    model_filename = f'maf_reimpl_{variant}.pth'
    print("Model is Loading..")
    model.load_state_dict(torch.load(os.path.join(path, model_filename)))
    model.eval()
    print("Loaded.")

    test_labels, test_preds, test_probs = [], [], []

    print("Start Evaluating..")
    with torch.no_grad(), tqdm(test_loader, desc="Testing", unit="batch") as t:
        for batch in t:
            images = batch['image'].to(device)
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].float().to(device)

            outputs = model(images, input_ids, attention_mask)
            probs = F.softmax(outputs, dim=1).cpu().numpy()
            preds = torch.argmax(outputs, dim=1).cpu().numpy()

            test_labels.extend(labels.cpu().numpy())
            test_preds.extend(preds)
            test_probs.extend(probs)

    print("Evaluation Done.")
    return test_labels, test_preds, np.array(test_probs)
