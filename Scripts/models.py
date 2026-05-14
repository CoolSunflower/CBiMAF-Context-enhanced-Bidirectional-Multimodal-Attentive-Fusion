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
from sentence_transformers import SentenceTransformer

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

class SupConLoss(nn.Module):
    """
    Supervised Contrastive Loss
    Paper: https://arxiv.org/abs/2004.11362
    
    This loss function encourages the model to learn representations where
    samples from the same class are close together and samples from different
    classes are far apart in the embedding space.
    """

    def __init__(self, temperature=0.07):
        """
        Initialize the Supervised Contrastive Loss.
        
        Args:
            temperature (float): Temperature parameter for scaling the logits.
                                Lower values make the distribution sharper.
        """
        super().__init__()
        self.temperature = temperature

    def forward(self, features, labels):
        """
        Compute the supervised contrastive loss.
        
        Args:
            features (Tensor): Feature embeddings of shape (batch_size, embedding_dim)
            labels (Tensor): Class labels of shape (batch_size,)
            
        Returns:
            loss (Tensor): Scalar loss value
        """
        device = features.device
        labels = labels.contiguous().view(-1, 1)

        # Create a mask where True indicates samples from the same class
        # mask[i,j] = 1 if label[i] == label[j], else 0
        mask = torch.eq(labels, labels.T).float().to(device)

        # Compute cosine similarity matrix scaled by temperature
        # Numerator: dot product of all feature pairs
        # Denominator: temperature parameter for controlling the scale
        anchor_dot_contrast = torch.div(
            torch.matmul(features, features.T),
            self.temperature
        )

        # Numerical stability: subtract max value from each row to prevent overflow
        # This doesn't change the softmax result but prevents numerical issues
        logits_max, _ = torch.max(
            anchor_dot_contrast,
            dim=1,
            keepdim=True
        )
        logits = anchor_dot_contrast - logits_max.detach()

        # Create a mask to remove self-comparisons (diagonal elements)
        # We don't want to compare a sample with itself
        logits_mask = torch.ones_like(mask) - torch.eye(mask.shape[0]).to(device)
        # Apply this mask to the positive pair mask
        mask = mask * logits_mask

        # Compute exp(logits) and apply the logits_mask to exclude self-comparisons
        exp_logits = torch.exp(logits) * logits_mask

        # Compute log probability for each sample
        # log(exp(logits[i,j]) / sum_k(exp(logits[i,k])))
        log_prob = logits - torch.log(
            exp_logits.sum(1, keepdim=True) + 1e-12  # Small epsilon for numerical stability
        )

        # Compute mean log probability only for positive pairs (same class samples)
        # mask selects only the positive pairs, sum gives total, then divide by number of positives
        mean_log_prob_pos = (
            mask * log_prob
        ).sum(1) / (mask.sum(1) + 1e-12)  # Small epsilon to avoid division by zero

        # Loss is the negative mean of mean_log_prob_pos across the batch
        # Negative because we want to maximize log probability (minimize negative log probability)
        loss = -mean_log_prob_pos.mean()

        return loss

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

        # Contribution 1: Context Encoder
        self.context_encoder = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
        for param in self.context_encoder.parameters():
            param.requires_grad = False  # Freeze context encoder parameters
        self.context_projection = nn.Linear(384, 768)  # Project context features to match attention dimension
        self.context_alpha = nn.Parameter(torch.tensor(0.5))  # Learnable weight for context features

        # Contribution 2: TEXT -> IMAGE
        self.text_to_image_attention = MultiheadAttention(
            d_model=768,
            nhead=num_heads
        )

        # Contribution 2: IMAGE -> TEXT
        self.image_to_text_attention = MultiheadAttention(
            d_model=768,
            nhead=num_heads
        )

        # Compute FC input size based on variant
        fc_input_size = 1536  # attention output always present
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

        self.projection_head = nn.Sequential(
            nn.Linear(fc_input_size, 256),
            nn.ReLU(),
            nn.Linear(256, 128)
        )

    def forward(self, image_input, input_ids, attention_mask, context_caption, return_features=False):

        # Extract visual features using CLIP
        image_features = self.clip(image_input)
        image_features = self.visual_linear(image_features)
        image_features = image_features.unsqueeze(1)
        # Apply average pooling to reduce the sequence length to 50
        image_features = F.adaptive_avg_pool1d(image_features.permute(0, 2, 1), 70).permute(0, 2, 1)


        # Extract BERT embeddings
        bert_outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        bert_output = bert_outputs.last_hidden_state

        # Contribution 1: Context Embedding
        with torch.no_grad():
            context_emb = self.context_encoder.encode(context_caption, convert_to_tensor=True, device=device)
        context_emb = context_emb.float().clone().detach()  # Ensure context embeddings are in float32
        context_emb = self.context_projection(context_emb)  # Project context features
        context_emb = context_emb.unsqueeze(1)  # Add sequence dimension
        context_emb = context_emb.repeat(1, bert_output.size(1), 1)  # Repeat context features across sequence length

        bert_output = bert_output + self.context_alpha * context_emb  # Fuse context with BERT embeddings

        # Apply multihead attention between visual_features and BERT embeddings
        # attention_output, _ = self.attention(
        #     query=image_features.permute(1, 0, 2),
        #     key=bert_output.permute(1, 0, 2),
        #     value=image_features.permute(1, 0, 2),
        #     mask=None
        # )
        # # Swap back the dimensions to (batch_size, seq_length, feature_size)
        # attention_output = attention_output.permute(1, 0, 2)

        # Contribution 2: Text-to-Image Attention & Image-to-Text Attention
        text_attended, text_attention_weights = self.text_to_image_attention(
            query=bert_output.permute(1, 0, 2),
            key=image_features.permute(1, 0, 2),
            value=image_features.permute(1, 0, 2),
            mask=None
        )
        image_attended, image_attention_weights = self.image_to_text_attention(
            query=image_features.permute(1, 0, 2),
            key=bert_output.permute(1, 0, 2),
            value=bert_output.permute(1, 0, 2),
            mask=None
        )

        # Restore batch-first format
        text_attended = text_attended.permute(1, 0, 2)
        image_attended = image_attended.permute(1, 0, 2)

        attention_output = torch.cat([text_attended, image_attended], dim=2)  # Concatenate attended features

        # Build fusion input based on variant
        components = [attention_output]
        if self.variant in ['full', 'no_tf']:
            components.append(image_features)
        if self.variant in ['full', 'no_vf']:
            components.append(bert_output)

        fusion_input = torch.cat(components, dim=2)
        fused = fusion_input.mean(1)
        logits = self.fc(fused)
        proj_features = self.projection_head(fused)
        proj_features = F.normalize(proj_features, dim=1)  # Normalize for contrastive loss

        if return_features:
            return (logits, proj_features), {
                'visual': image_features.mean(1),
                'textual': bert_output.mean(1),
                'fused': fused
            }
        return logits, proj_features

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
  contrastive_criterion = SupConLoss(temperature=0.07)
  contrastive_weight = 0.2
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
            logits, proj_features = model(images, input_ids, attention_mask, batch['context_caption'])
            ce_loss = criterion(logits, labels)
            supcon_loss = contrastive_criterion(proj_features, labels)
            loss = ce_loss + contrastive_weight * supcon_loss
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            total_accuracy += calculate_accuracy(logits, labels).item()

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

            logits, _ = model(images, input_ids, attention_mask, batch['context_caption'])
            preds = torch.argmax(logits, dim=1).cpu().numpy()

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

          logits, _ = model(images, input_ids, attention_mask, batch['context_caption'])
          probs = F.softmax(logits, dim=1).cpu().numpy()
          preds = torch.argmax(logits, dim=1).cpu().numpy()

          test_labels.extend(labels.cpu().numpy())
          test_preds.extend(preds)
          test_probs.extend(probs)

  print('Evaluation Done.')
  print("--------------------------------")
  return test_labels, test_preds, np.array(test_probs)
