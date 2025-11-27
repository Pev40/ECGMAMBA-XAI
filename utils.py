"""
Utilidades para el entrenamiento y evaluación de S²M²ECG
"""
import torch
import numpy as np
import json
from pathlib import Path


def load_checkpoint(checkpoint_path, model, optimizer=None, scheduler=None):
    """
    Cargar checkpoint de entrenamiento
    """
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    if scheduler is not None and 'scheduler_state_dict' in checkpoint:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    epoch = checkpoint.get('epoch', 0)
    metrics = checkpoint.get('val_metrics', {})
    
    return epoch, metrics


def get_model_summary(model, input_shape=(1, 12, 2500)):
    """
    Obtener resumen del modelo
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    # Calcular FLOPs aproximados (requiere thop o fvcore)
    try:
        from thop import profile, clever_format
        dummy_input = torch.randn(*input_shape)
        flops, params = profile(model, inputs=(dummy_input,), verbose=False)
        flops_str, params_str = clever_format([flops, params], "%.3f")
        return {
            'total_params': total_params,
            'trainable_params': trainable_params,
            'flops': flops_str,
            'params_formatted': params_str
        }
    except ImportError:
        return {
            'total_params': total_params,
            'trainable_params': trainable_params,
            'flops': 'N/A (instalar thop para calcular)'
        }


def save_predictions(predictions, labels, filenames, output_file):
    """
    Guardar predicciones en formato JSON
    """
    results = []
    for pred, label, filename in zip(predictions, labels, filenames):
        results.append({
            'filename': filename,
            'prediction': pred.tolist() if isinstance(pred, np.ndarray) else pred,
            'ground_truth': label.tolist() if isinstance(label, np.ndarray) else label
        })
    
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"Predicciones guardadas en {output_file}")


def print_class_distribution(labels_file, hierarchy_file=None):
    """
    Imprimir distribución de clases
    """
    with open(labels_file, 'r') as f:
        labels_dict = json.load(f)
    
    class_counts = {}
    total_samples = len(labels_dict)
    
    for sample_labels in labels_dict.values():
        if isinstance(sample_labels, list):
            for label in sample_labels:
                class_counts[label] = class_counts.get(label, 0) + 1
    
    # Ordenar por frecuencia
    sorted_counts = sorted(class_counts.items(), key=lambda x: x[1], reverse=True)
    
    print(f"\nDistribución de clases ({total_samples} muestras):")
    print(f"{'Código SNOMED':<15} {'Conteo':<10} {'Porcentaje':<10}")
    print("-" * 40)
    
    for code, count in sorted_counts[:20]:  # Top 20
        percentage = (count / total_samples) * 100
        print(f"{code:<15} {count:<10} {percentage:>6.2f}%")
    
    if hierarchy_file:
        with open(hierarchy_file, 'r') as f:
            hierarchy = json.load(f)
            fine_codes = set(hierarchy.get('fine_codes', []))
            print(f"\nCódigos en jerarquía: {len(fine_codes)}")
            print(f"Códigos en datos: {len(class_counts)}")
            missing = fine_codes - set(class_counts.keys())
            if missing:
                print(f"Códigos sin ejemplos: {len(missing)}")


def count_parameters(model):
    """
    Contar parámetros del modelo
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return {
        'total': total,
        'trainable': trainable,
        'non_trainable': total - trainable
    }


def set_seed(seed=42):
    """
    Establecer semilla para reproducibilidad
    """
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False







