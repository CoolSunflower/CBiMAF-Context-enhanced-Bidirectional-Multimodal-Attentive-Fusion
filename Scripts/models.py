import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
import torch.optim as optim
from torch.optim import lr_scheduler
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup
from tqdm import tqdm
from madgrad import MADGRAD
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score
import clip
import os
import numpy as np

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
# print("Device:",device)


# Define the MultiheadAttention class
class MultiheadAttention(nn.Module):
    def __init__(self, d_model, nhead, dropout=0.1):
        super(MultiheadAttention, self).__init__()
        self.attention = nn.MultiheadAttention(d_model, nhead, dropout=dropout)

    def forward(self, query, key, value, mask=None):
        output, attn_weights = self.attention(query, key, value, attn_mask=mask)
        return output, attn_weights


clip_model, preprocess = clip.load("ViT-B/32", device=device)
clip_model = clip_model.visual

# Convert model's weights to single-precision
clip_model = clip_model.float()

# Create an instance of the CLIP model
clip_model = clip_model.to(device)

# Freeze the parameters of the CLIP model
for param in clip_model.parameters():
    param.requires_grad = False   



# Define the model in PyTorch
class MAF(nn.Module):
    def __init__(self, clip_model, num_classes, num_heads, variant='full'):
        super(MAF, self).__init__()
        self.variant = variant  # 'full', 'no_vf', 'no_tf', 'no_vf_tf'

        # Visual feature extractor (CLIP)
        self.clip = clip_model # Load the CLIP model
        self.visual_linear = nn.Linear(512, 768)

        # Textual feature extractor (BERT)
        self.bert = AutoModel.from_pretrained("sagorsarker/bangla-bert-base")

        # Multihead attention
        self.attention = MultiheadAttention(d_model=768, nhead=num_heads)

        # Compute FC input size based on variant
        fc_input_size = 768  # attention output always present
        if variant in ['full', 'no_tf']:
            fc_input_size += 768  # add VF
        if variant in ['full', 'no_vf']:
            fc_input_size += 768  # add TF

        # Fully connected layers
        self.fc = nn.Sequential(
            nn.Linear(fc_input_size, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

    def forward(self, image_input, input_ids, attention_mask, return_features=False):

        # Extract visual features using CLIP
        image_features = self.clip(image_input)
        image_features = self.visual_linear(image_features)
        image_features = image_features.unsqueeze(1)
        # Apply average pooling to reduce the sequence length to 50
        image_features = F.adaptive_avg_pool1d(image_features.permute(0, 2, 1), 70).permute(0, 2, 1)


        # Extract BERT embeddings
        bert_outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        bert_output = bert_outputs.last_hidden_state

        # Apply multihead attention between visual_features and BERT embeddings
        attention_output, _ = self.attention(
            query=image_features.permute(1, 0, 2),
            key=bert_output.permute(1, 0, 2),
            value=image_features.permute(1, 0, 2),
            mask=None
        )

        # Swap back the dimensions to (batch_size, seq_length, feature_size)
        attention_output = attention_output.permute(1, 0, 2)

        # Build fusion input based on variant
        components = [attention_output]
        if self.variant in ['full', 'no_tf']:
            components.append(image_features)
        if self.variant in ['full', 'no_vf']:
            components.append(bert_output)

        fusion_input = torch.cat(components, dim=2)
        fused = fusion_input.mean(1)
        output = self.fc(fused)

        if return_features:
            return output, {
                'visual': image_features.mean(1),
                'textual': bert_output.mean(1),
                'fused': fused
            }
        return output


# Define a function to calculate accuracy
def calculate_accuracy(predictions, targets):
    # For multi-class classification, you can use torch.argmax to get the predicted class
    predictions = torch.argmax(predictions, dim=1)
    correct = (predictions == targets).float()
    accuracy = correct.sum() / len(correct)
    return accuracy



# num_epochs = 1

def train(train_loader, val_loader, path, heads, epochs, lr_rate, variant='full', patience=5, min_delta=0.0):

  # Create an instance of the model
  num_classes = 5  # Number of output classes
  num_heads = heads  # Number of attention heads for multihead attention
  model = MAF(clip_model, num_classes, num_heads, variant=variant)
  model = model.to(device)

  # Define loss and optimizer
  criterion = nn.CrossEntropyLoss()
  optimizer = torch.optim.AdamW(model.parameters(), lr=lr_rate,  weight_decay = 0.01)

  # Define learning rate scheduler
  num_epochs = epochs
  num_training_steps = num_epochs * len(train_loader)
  lr_scheduler = get_linear_schedule_with_warmup(
      optimizer,
      num_warmup_steps=0,
      num_training_steps=num_training_steps)


  # Training loop
  best_val_accuracy = 0.0
  epochs_no_improve = 0
  history = {'train_loss': [], 'train_acc': [], 'val_acc': []}

  model_filename = f'maf_model_{variant}.pth'

  print(f"Start Training MAF ({variant}) on MIMOSA")
  print("--------------------------------")
  print("Attention Heads#:",heads)
  print("Epochs#:",epochs)
  print("Learning Rate:",lr_rate )
  print("Early Stopping Patience:",patience)
  print("--------------------------------")
  for epoch in range(num_epochs):
    model.train()
    total_loss = 0
    total_accuracy = 0

    # Wrap the train_loader with tqdm for the progress bar
    with tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}", unit="batch") as t:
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

            # Update the tqdm progress bar
            t.set_postfix(loss=total_loss / (t.n + 1), acc=total_accuracy / (t.n + 1))

    # Calculate training accuracy and loss
    avg_train_loss = total_loss / len(train_loader)
    avg_train_accuracy = total_accuracy / len(train_loader)

    # Validation loop
    model.eval()
    val_labels = []
    val_preds = []
    with torch.no_grad():
        for batch in tqdm(val_loader, desc=f"Validation", unit="batch"):
            images = batch['image'].to(device)
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)

            outputs = model(images, input_ids, attention_mask)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()

            val_labels.extend(labels.cpu().numpy())
            val_preds.extend(preds)

    # Calculate validation accuracy and loss
    val_accuracy = accuracy_score(val_labels, val_preds)

    history['train_loss'].append(avg_train_loss)
    history['train_acc'].append(avg_train_accuracy)
    history['val_acc'].append(val_accuracy)

    print(f"Epoch {epoch + 1}/{num_epochs}, Train Loss: {avg_train_loss:.4f}, Train Acc: {avg_train_accuracy * 100:.2f}%, Val Acc: {val_accuracy * 100:.2f}%")

    # Save the model with the best validation accuracy
    if val_accuracy > best_val_accuracy + min_delta:
        best_val_accuracy = val_accuracy
        epochs_no_improve = 0
        torch.save(model.state_dict(), os.path.join(path, model_filename))
        print("Model Saved.")
    else:
        epochs_no_improve += 1
        if epochs_no_improve >= patience:
            print(f"Early stopping triggered after {epoch + 1} epochs (no improvement for {patience} epochs).")
            break

    lr_scheduler.step()  # Update learning rate

  print(f"Best Validation Accuracy: {best_val_accuracy * 100:.2f}%")
  print("--------------------------------")
  return model, history


def evaluation(path, model, test_loader, variant='full'):
  # Load the saved model (fallback to maf_model.pth for backward compatibility)
  model_filename = f'maf_model_{variant}.pth'
  model_path = os.path.join(path, model_filename)
  if not os.path.exists(model_path) and variant == 'full': # Backward compatibility
      model_path = os.path.join(path, 'maf_model.pth')
  print("Model is Loading..")
  model.load_state_dict(torch.load(model_path))
  model.eval()
  print("Loaded.")

  test_labels = []
  test_preds = []
  test_probs = []

  print("--------------------------------")
  print("Start Evaluating..")
 # testing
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

  print('Evaluation Done.')
  print("--------------------------------")
  return test_labels, test_preds, np.array(test_probs)
