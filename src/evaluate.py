import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import DataLoader
from torchvision import transforms
from nltk.translate.bleu_score import corpus_bleu
from nltk.translate.meteor_score import meteor_score
from torchmetrics.text.rouge import ROUGEScore
from tqdm import tqdm
import os
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
import random
import textwrap
import nltk
nltk.download('wordnet', quiet=True)

from final_project.src.utils import Config, ArtemisDataset
from final_project.src.decoders.decoder_rnn import ImageCaptioningModel as vanilla_rnn_model
from final_project.src.decoders_w_simple_attention.decoder_rnn import ImageCaptioningModel as rnn_simple_model
from final_project.src.decoders_w_multihead_attention.decoder_rnn import ImageCaptioningModel as rnn_multihead_model
from final_project.src.decoders_w_multihead_attention.decoder_transformer import ImageCaptioningModel as transformer_model
from final_project.src.inference import rebuild_vocab_mapping
from final_project.src.inference import generate_caption_beam_search

# Configuration for evaluation
MODELS_TO_EVALUATE = {
    'RNN Vanilla': {
        'type': 'vanilla_rnn',
        'path': os.path.join(Config.ROOT_DIR, "processed_artemis/artemis_captioner_vanilla_rnn.pth")
    },
    'RNN Simple Attention': {
        'type': 'rnn_simple',
        'path': os.path.join(Config.ROOT_DIR, "processed_artemis/artemis_captioner_rnn_simple_attn.pth")
    },
    'RNN Multi-head': {
        'type': 'rnn_multihead',
        'path': os.path.join(Config.ROOT_DIR, "processed_artemis/artemis_captioner_rnn_multihead_full_dataset.pth")
    },
    'Transformer': {
        'type': 'transformer',
        'path': os.path.join(Config.ROOT_DIR, "processed_artemis/artemis_captioner_resnet_transformer_full_dataset.pth")
    }
}

class AverageMeter(object):
    def __init__(self):
        self.reset()
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

def accuracy(scores, targets, k):
    batch_size = targets.size(0)
    _, ind = scores.topk(k, 1, True, True)
    correct = ind.eq(targets.view(-1, 1).expand_as(ind))
    correct_total = correct.view(-1).float().sum()
    return correct_total.item() * (100.0 / batch_size)

def initialize_model(model_type=None, vocab_size=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Model Initialization
    if model_type == 'vanilla_rnn':
        ModelClass = vanilla_rnn_model
    elif model_type == 'rnn_multihead':
        ModelClass = rnn_multihead_model
    elif model_type == 'rnn_simple':
        ModelClass = rnn_simple_model
    elif model_type == 'transformer':
        ModelClass = transformer_model
    else:
        print(f"Unknown model type: {model_type}")
        return None

    if model_type == 'transformer':
        model = ModelClass(
            vocab_size=vocab_size,
            embed_dim=Config.EMBED_DIM,
            hidden_dim=Config.HIDDEN_DIM,
            num_layers=Config.NUM_LAYERS,
            num_heads=Config.NUM_HEADS,
            dropout=Config.DROPOUT
        ).to(device)
    elif model_type in ['vanilla_rnn', 'rnn_simple']:
        model = ModelClass(
            vocab_size=vocab_size,
            embed_dim=Config.EMBED_DIM,
            hidden_dim=Config.HIDDEN_DIM,
            dropout=Config.DROPOUT,
        ).to(device)
    else:
        model = ModelClass(
            vocab_size=vocab_size,
            embed_dim=Config.EMBED_DIM,
            hidden_dim=Config.HIDDEN_DIM,
            dropout=Config.DROPOUT,
            num_heads=Config.NUM_HEADS
        ).to(device)

    return model

def evaluate_single_model(model_name, model_type, model_path, dataset, device):
    print(f"\n>>> Evaluating {model_name} (Type: {model_type})...")

    idx_to_word = rebuild_vocab_mapping(dataset)
    vocab_size = dataset.vocab_size
    vocab_size = 14469
    print(f"Using dataset vocab size: {vocab_size}")

    model = initialize_model(model_type=model_type, vocab_size=vocab_size)

    # Load Weights
    if os.path.exists(model_path):
        try:
            print(f"Loading weights from {model_path}...")
            checkpoint = torch.load(model_path, map_location=device)
            if 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
            elif 'state_dict' in checkpoint:
                model.load_state_dict(checkpoint['state_dict'])
            else:
                model.load_state_dict(checkpoint)
            print("Weights loaded successfully.")
        except Exception as e:
            print(f"Error loading weights: {e}")
            return None
    else:
        print(f"Checkpoint NOT found at {model_path}. Skipping.")
        return None

    model.eval()
    dataloader = DataLoader(dataset, batch_size=Config.BATCH_SIZE, shuffle=False, num_workers=0)
    criterion = nn.CrossEntropyLoss(ignore_index=Config.PAD_IDX).to(device)

    losses = AverageMeter()
    top5accs = AverageMeter()
    references = []
    hypotheses = []

    print("Starting Evaluation...")
    with torch.no_grad():
        for i, (imgs, caps) in enumerate(tqdm(dataloader, desc=f"Eval {model_name}")):
            # [Debugging] Uncomment next line to run only 5 batches
            # if i > 5:
            #     print('Finished evaluation w/ 5 batches')
            #     break

            imgs = imgs.to(device)
            caps = torch.clamp(caps, min=0, max=vocab_size - 1).to(device)
            caplens = (caps != Config.PAD_IDX).sum(dim=1)

            try:
                # Forward
                if model_type in ['transformer', 'rnn_multihead', 'vanilla_rnn', 'rnn_simple']:
                    scores = model(imgs, caps[:, :-1])
                    targets = caps[:, 1:]

                    # Flatten for Loss calculation
                    scores_flat = scores.reshape(-1, vocab_size)
                    targets_flat = targets.reshape(-1)

                    # Loss
                    loss = criterion(scores_flat, targets_flat)
                    losses.update(loss.item(), sum(caplens))

                    # Accuracy
                    non_pad_mask = targets_flat != Config.PAD_IDX
                    if non_pad_mask.sum() > 0:
                        top5 = accuracy(scores_flat[non_pad_mask], targets_flat[non_pad_mask], 5)
                        top5accs.update(top5, non_pad_mask.sum().item())

                    scores_copy = scores
                    targets_list = targets.tolist()
                else:
                    print('This model is not supported. Skipping!')
                    return None

                # Decoding
                _, preds = torch.max(scores_copy, dim=2)
                preds = preds.tolist()

                for j in range(len(preds)):
                    # Prediction
                    pred_sent = [
                        idx_to_word.get(idx, '<unk>')
                        for idx in preds[j]
                        if idx not in [Config.SOS_IDX, Config.PAD_IDX, Config.EOS_IDX]
                    ]
                    hypotheses.append(pred_sent)

                    # Reference
                    ref_sent = [
                        idx_to_word.get(idx, '<unk>')
                        for idx in targets_list[j]
                        if idx not in [Config.SOS_IDX, Config.PAD_IDX, Config.EOS_IDX]
                    ]
                    references.append([ref_sent])

            except Exception as e:
                print(f"Error in batch {i}: {e}")
                import traceback
                traceback.print_exc()
                break

    # Calculate all metrics
    print("Calculating metrics...")
    # BLEU 1-4
    bleu1 = corpus_bleu(references, hypotheses, weights=(1.0, 0, 0, 0))
    bleu2 = corpus_bleu(references, hypotheses, weights=(0.5, 0.5, 0, 0))
    bleu3 = corpus_bleu(references, hypotheses, weights=(0.33, 0.33, 0.33, 0))
    bleu4 = corpus_bleu(references, hypotheses, weights=(0.25, 0.25, 0.25, 0.25))

    # ROUGE
    rouge = ROUGEScore()
    hyp_strs = [" ".join(h) for h in hypotheses]
    ref_strs = [" ".join(r[0]) for r in references]
    rouge_scores = rouge(hyp_strs, ref_strs)

    # METEOR
    meteor_scores = []
    for i in range(len(references)):
        score = meteor_score([references[i][0]], hypotheses[i])
        meteor_scores.append(score)

    meteor_avg = sum(meteor_scores) / len(meteor_scores)

    final_loss = losses.avg
    if isinstance(final_loss, torch.Tensor):
        final_loss = final_loss.item()

    return {
        'Model': model_name,
        'Test Loss': final_loss,
        'Top-5 Acc (%)': top5accs.avg,
        'BLEU-1': bleu1,
        'BLEU-2': bleu2,
        'BLEU-3': bleu3,
        'BLEU-4': bleu4,
        'ROUGE-L': rouge_scores['rougeL_fmeasure'].item(),
        'METEOR': meteor_avg
    }

def evaluate_all(split='test'):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Starting evaluation on {device}...")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    ])

    print(f"Evaluating on {split}...")
    dataset = ArtemisDataset(Config.PICKLE_PATH, transform=transform, split=split)
    results = []

    for name, config in MODELS_TO_EVALUATE.items():
        res = evaluate_single_model(name, config['type'], config['path'], dataset, device)
        if res:
            results.append(res)

    if results:
        df = pd.DataFrame(results)
        print("\n" + "="*100)
        print("Evaluation results:")
        print("="*100)
        print(df.to_string(index=False))
        print("="*100 + "\n")

        df.to_csv("evaluation_results.csv", index=False)
        print("Results saved to evaluation_results.csv")
    else:
        print("No models were successfully evaluated.")

def run_qualitative_comparison_multi_images(image_indices=[1,10,20], split='test'):
    print("\n" + "=" * 60)
    print(f"Starting qualitative comparison on {split}...")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load dataset
    dataset = ArtemisDataset(Config.PICKLE_PATH, split=split)
    # Rebuild vocab map
    idx_to_word = rebuild_vocab_mapping(dataset)
    vocab_size = dataset.vocab_size
    vocab_size = 14469
    print(f"Using dataset vocab size: {vocab_size}")

    fig, axes = plt.subplots(1, len(image_indices), figsize=(20, 20))
    for i in range(len(image_indices)):
        img_idx = image_indices[i]
        row = dataset.df.iloc[img_idx]
        parts = row['img_path'].split('/')
        relative_path = os.path.join(*parts[-2:])
        print(f'relative path: {relative_path}, parts: {parts}')
        full_img_path = os.path.join(Config.ROOT_DIR, "images", relative_path)

        if not os.path.exists(full_img_path):
            print(f"Cannot find image at {full_img_path}! Skipping qualitative test.")
            return

        print(f"Selected Image Index: {img_idx}")
        print(f"Path: {full_img_path}")
        print(f"Ground Truth: {row['utterance']}")

        ax = axes[i]
        try:
            img = Image.open(full_img_path).convert("RGB")
            ax.imshow(img)
        except Exception as e:
            print(f"Error loading image: {e}")
            ax.text(0.5, 0.5, "Image Load Error", ha='center')

        ax.set_title(row['emotion'].capitalize(), fontsize=16, fontweight='bold', color='black', pad=10)
        ax.axis('off')

        captions_text = ""
        gt_text = textwrap.fill(row['utterance'], width=50)
        captions_text += f"[Ground Truth]:\n{gt_text}\n\n"

        for name, config in MODELS_TO_EVALUATE.items():
            print(f"Processing {name}...")

            model = initialize_model(model_type=config['type'], vocab_size=vocab_size)

            # Load Weights
            model_path = config['path']
            if os.path.exists(model_path):
                try:
                    print(f"Loading weights from {model_path}...")
                    checkpoint = torch.load(model_path, map_location=device)
                    if 'model_state_dict' in checkpoint:
                        model.load_state_dict(checkpoint['model_state_dict'])
                    elif 'state_dict' in checkpoint:
                        model.load_state_dict(checkpoint['state_dict'])
                    else:
                        model.load_state_dict(checkpoint)
                    print("Weights loaded successfully.")
                except Exception as e:
                    print(f"Error loading weights: {e}")
                    return None
            else:
                print(f"Checkpoint NOT found at {model_path}. Skipping.")
                return None

            gen_cap = generate_caption_beam_search(model, full_img_path, vocab_size, idx_to_word, beam_width=5)
            wrapped_cap = textwrap.fill(gen_cap, width=50)
            captions_text += f"[{name}]:\n{wrapped_cap}\n\n"

        ax.text(0.0, -0.05, captions_text, transform=ax.transAxes,
            fontsize=16, verticalalignment='top', ha='left')

    plt.subplots_adjust(bottom=0.3, wspace=0.3)
    save_path = "qualitative_result.png"
    plt.savefig(save_path, bbox_inches='tight')
    print(f"\nSaved comparison image to {save_path}")

if __name__ == "__main__":
    # Evaluate all models with Test Loss/Top-5 Acc/BLEU1-4/ROUGE-L/METEOR on full datasets
    # evaluate_all(split='test')

    # Generate captions on three test images for all models
    run_qualitative_comparison_multi_images(image_indices=[121,141,151], split='test')
