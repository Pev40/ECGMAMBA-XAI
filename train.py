"""
Script de entrenamiento para S²M²ECG
Basado en el paper: S²M²ECG: Spatio-Temporal bi-DIRECTIONAL State Space Model 
Enabled Multi-branch Mamba for ECG
"""
import os
import argparse
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import time
from pathlib import Path

from model.model import S2M2ECG
from dataset import ECGDataset


def calculate_metrics(pred, target, threshold=0.5):
    """
    Calcular métricas para clasificación multi-label
    """
    pred_binary = (pred > threshold).float()
    
    # Exactitud por muestra (exactamente igual)
    correct = (pred_binary == target).all(dim=1).float()
    exact_accuracy = correct.mean().item()
    
    # Exactitud por clase
    class_correct = (pred_binary == target).float()
    class_accuracy = class_correct.mean().item()
    
    # F1 score
    tp = (pred_binary * target).sum(dim=0)
    fp = (pred_binary * (1 - target)).sum(dim=0)
    fn = ((1 - pred_binary) * target).sum(dim=0)
    
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * (precision * recall) / (precision + recall + 1e-8)
    
    macro_f1 = f1.mean().item()
    
    return {
        'exact_accuracy': exact_accuracy,
        'class_accuracy': class_accuracy,
        'macro_f1': macro_f1,
        'precision': precision.mean().item(),
        'recall': recall.mean().item()
    }


def train_epoch(model, dataloader, criterion, optimizer, device, epoch, writer=None):
    """Entrenar una época"""
    model.train()
    total_loss = 0.0
    all_preds = []
    all_targets = []
    
    pbar = tqdm(dataloader, desc=f'Epoch {epoch} [Train]')
    for batch_idx, (signals, labels, _) in enumerate(pbar):
        signals = signals.to(device)
        labels = labels.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(signals)
        
        # Calcular pérdida
        loss = criterion(outputs, labels)
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        # Métricas
        total_loss += loss.item()
        all_preds.append(torch.sigmoid(outputs).detach().cpu())
        all_targets.append(labels.detach().cpu())
        
        # Actualizar barra de progreso
        pbar.set_postfix({'loss': loss.item()})
        
        # Log a tensorboard cada N batches
        if writer and batch_idx % 100 == 0:
            global_step = epoch * len(dataloader) + batch_idx
            writer.add_scalar('Train/BatchLoss', loss.item(), global_step)
    
    # Calcular métricas de la época
    all_preds = torch.cat(all_preds, dim=0)
    all_targets = torch.cat(all_targets, dim=0)
    metrics = calculate_metrics(all_preds, all_targets)
    avg_loss = total_loss / len(dataloader)
    
    metrics['loss'] = avg_loss
    
    if writer:
        writer.add_scalar('Train/Loss', avg_loss, epoch)
        writer.add_scalar('Train/ExactAccuracy', metrics['exact_accuracy'], epoch)
        writer.add_scalar('Train/MacroF1', metrics['macro_f1'], epoch)
        writer.add_scalar('Train/ClassAccuracy', metrics['class_accuracy'], epoch)
    
    return metrics


def validate_epoch(model, dataloader, criterion, device, epoch, writer=None):
    """Validar una época"""
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        pbar = tqdm(dataloader, desc=f'Epoch {epoch} [Val]')
        for signals, labels, _ in pbar:
            signals = signals.to(device)
            labels = labels.to(device)
            
            # Forward pass
            outputs = model(signals)
            loss = criterion(outputs, labels)
            
            # Métricas
            total_loss += loss.item()
            all_preds.append(torch.sigmoid(outputs).cpu())
            all_targets.append(labels.cpu())
            
            pbar.set_postfix({'loss': loss.item()})
    
    # Calcular métricas
    all_preds = torch.cat(all_preds, dim=0)
    all_targets = torch.cat(all_targets, dim=0)
    metrics = calculate_metrics(all_preds, all_targets)
    avg_loss = total_loss / len(dataloader)
    
    metrics['loss'] = avg_loss
    
    if writer:
        writer.add_scalar('Val/Loss', avg_loss, epoch)
        writer.add_scalar('Val/ExactAccuracy', metrics['exact_accuracy'], epoch)
        writer.add_scalar('Val/MacroF1', metrics['macro_f1'], epoch)
        writer.add_scalar('Val/ClassAccuracy', metrics['class_accuracy'], epoch)
    
    return metrics


def main():
    parser = argparse.ArgumentParser(description='Entrenar S²M²ECG')
    
    # Datos
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Directorio con archivos WFDB')
    parser.add_argument('--processed_dir', type=str, default='./processed',
                        help='Directorio con archivos procesados')
    parser.add_argument('--train_labels', type=str, 
                        default='processed/train_labels.json',
                        help='Archivo JSON con labels de entrenamiento')
    parser.add_argument('--val_labels', type=str,
                        default='processed/val_labels.json',
                        help='Archivo JSON con labels de validación')
    parser.add_argument('--hierarchy_file', type=str,
                        default='processed/labels_hierarchy.json',
                        help='Archivo JSON con jerarquía de labels')
    
    # Hiperparámetros del modelo
    parser.add_argument('--seq_len', type=int, default=2500,
                        help='Longitud de secuencia (default: 2500)')
    parser.add_argument('--num_leads', type=int, default=12,
                        help='Número de leads (default: 12)')
    parser.add_argument('--patch_size', type=int, default=25,
                        help='Tamaño de patch (default: 25)')
    parser.add_argument('--d_model', type=int, default=192,
                        help='Dimensión del modelo (default: 192)')
    parser.add_argument('--n_layers', type=int, default=12,
                        help='Número de capas (default: 12)')
    parser.add_argument('--d_state', type=int, default=16,
                        help='Estado de Mamba (default: 16)')
    parser.add_argument('--d_conv', type=int, default=4,
                        help='Kernel de convolución (default: 4)')
    parser.add_argument('--expand', type=int, default=2,
                        help='Factor de expansión (default: 2)')
    
    # Hiperparámetros de entrenamiento
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size (default: 32)')
    parser.add_argument('--learning_rate', type=float, default=1e-4,
                        help='Learning rate (default: 1e-4)')
    parser.add_argument('--weight_decay', type=float, default=1e-5,
                        help='Weight decay (default: 1e-5)')
    parser.add_argument('--num_epochs', type=int, default=100,
                        help='Número de épocas (default: 100)')
    parser.add_argument('--warmup_epochs', type=int, default=5,
                        help='Épocas de warmup (default: 5)')
    
    # Otros
    parser.add_argument('--device', type=str, default='cuda',
                        help='Dispositivo (cuda/cpu)')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Número de workers para DataLoader')
    parser.add_argument('--save_dir', type=str, default='./checkpoints',
                        help='Directorio para guardar checkpoints')
    parser.add_argument('--log_dir', type=str, default='./logs',
                        help='Directorio para logs de TensorBoard')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path al checkpoint para continuar entrenamiento')
    parser.add_argument('--augment', action='store_true',
                        help='Aplicar data augmentation')
    
    args = parser.parse_args()
    
    # Configurar dispositivo
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Usando dispositivo: {device}")
    
    # Crear directorios
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    
    # Cargar jerarquía de labels para obtener num_classes
    with open(args.hierarchy_file, 'r') as f:
        hierarchy = json.load(f)
        num_classes = len(hierarchy['fine_codes'])
    
    print(f"Número de clases: {num_classes}")
    
    # Crear datasets
    print("Cargando datasets...")
    train_dataset = ECGDataset(
        data_dir=args.data_dir,
        labels_file=args.train_labels,
        label_mapping_file=args.hierarchy_file,
        seq_len=args.seq_len,
        num_leads=args.num_leads,
        normalize=True,
        augment=args.augment,
        split='train'
    )
    
    val_dataset = ECGDataset(
        data_dir=args.data_dir,
        labels_file=args.val_labels,
        label_mapping_file=args.hierarchy_file,
        seq_len=args.seq_len,
        num_leads=args.num_leads,
        normalize=True,
        augment=False,
        split='val'
    )
    
    # Crear dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True if device.type == 'cuda' else False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True if device.type == 'cuda' else False
    )
    
    # Crear modelo
    print("Creando modelo...")
    model = S2M2ECG(
        num_classes=num_classes,
        seq_len=args.seq_len,
        num_leads=args.num_leads,
        patch_size=args.patch_size,
        d_model=args.d_model,
        n_layers=args.n_layers,
        d_state=args.d_state,
        d_conv=args.d_conv,
        expand=args.expand
    ).to(device)
    
    # Contar parámetros
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total de parámetros: {total_params:,}")
    print(f"Parámetros entrenables: {trainable_params:,}")
    
    # Loss y optimizador
    criterion = nn.BCEWithLogitsLoss()
    
    # Optimizador con warmup
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay
    )
    
    # Scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.num_epochs - args.warmup_epochs,
        eta_min=1e-6
    )
    
    # TensorBoard
    writer = SummaryWriter(log_dir=args.log_dir)
    
    # Resume training
    start_epoch = 0
    best_val_f1 = 0.0
    
    if args.resume:
        print(f"Cargando checkpoint desde {args.resume}...")
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_val_f1 = checkpoint.get('best_val_f1', 0.0)
        print(f"Continuando desde época {start_epoch}")
    
    # Entrenamiento
    print("\nIniciando entrenamiento...")
    for epoch in range(start_epoch, args.num_epochs):
        # Warmup
        if epoch < args.warmup_epochs:
            warmup_lr = args.learning_rate * (epoch + 1) / args.warmup_epochs
            for param_group in optimizer.param_groups:
                param_group['lr'] = warmup_lr
        
        # Entrenar
        train_metrics = train_epoch(model, train_loader, criterion, optimizer, 
                                   device, epoch, writer)
        
        # Validar
        val_metrics = validate_epoch(model, val_loader, criterion, device, epoch, writer)
        
        # Scheduler step (después de warmup)
        if epoch >= args.warmup_epochs:
            scheduler.step()
        
        # Guardar checkpoint
        is_best = val_metrics['macro_f1'] > best_val_f1
        if is_best:
            best_val_f1 = val_metrics['macro_f1']
        
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'train_metrics': train_metrics,
            'val_metrics': val_metrics,
            'best_val_f1': best_val_f1,
            'args': vars(args)
        }
        
        # Guardar último checkpoint
        torch.save(checkpoint, os.path.join(args.save_dir, 'last_checkpoint.pth'))
        
        # Guardar mejor modelo
        if is_best:
            torch.save(checkpoint, os.path.join(args.save_dir, 'best_model.pth'))
            print(f"✓ Nuevo mejor modelo guardado (F1: {best_val_f1:.4f})")
        
        # Log
        print(f"\nÉpoca {epoch+1}/{args.num_epochs}")
        print(f"  Train - Loss: {train_metrics['loss']:.4f}, "
              f"Exact Acc: {train_metrics['exact_accuracy']:.4f}, "
              f"F1: {train_metrics['macro_f1']:.4f}")
        print(f"  Val   - Loss: {val_metrics['loss']:.4f}, "
              f"Exact Acc: {val_metrics['exact_accuracy']:.4f}, "
              f"F1: {val_metrics['macro_f1']:.4f}")
        print(f"  LR: {optimizer.param_groups[0]['lr']:.6f}")
    
    writer.close()
    print("\n✓ Entrenamiento completado!")


if __name__ == '__main__':
    main()







