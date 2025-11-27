"""
Script de preprocesamiento para preparar datos ECG para entrenamiento
Lee archivos WFDB y genera diccionario de labels
"""
import os
import json
import argparse
from pathlib import Path
from collections import defaultdict
import wfdb


def extract_labels_from_hea(data_dir, recursive=True):
    """
    Extraer labels desde archivos .hea de WFDB
    Retorna diccionario {filename: [list of SNOMED codes]}
    """
    labels_dict = {}
    labels_set = set()
    
    data_path = Path(data_dir)
    
    if recursive:
        hea_files = list(data_path.rglob("*.hea"))
    else:
        hea_files = list(data_path.glob("*.hea"))
    
    print(f"Procesando {len(hea_files)} archivos .hea...")
    
    for hea_file in hea_files:
        try:
            base_name = hea_file.stem
            # Leer archivo header
            record = wfdb.rdheader(str(hea_file.parent / base_name))
            
            # Extraer diagnóstico desde comentarios
            dx_codes = []
            if hasattr(record, 'comments'):
                for comment in record.comments:
                    if comment.startswith('#Dx:'):
                        # Formato: #Dx: 164889003,59118001,164934002
                        codes_str = comment.replace('#Dx:', '').strip()
                        if codes_str:
                            codes = [c.strip() for c in codes_str.split(',') if c.strip()]
                            dx_codes.extend(codes)
                            labels_set.update(codes)
            
            if dx_codes:
                # Usar ruta relativa como clave (normalizar separadores)
                rel_path = os.path.relpath(str(hea_file.parent / base_name), data_dir)
                rel_path = rel_path.replace('\\', '/')  # Normalizar a /
                labels_dict[rel_path] = dx_codes
        
        except Exception as e:
            print(f"Error procesando {hea_file}: {e}")
            continue
    
    print(f"Total de archivos procesados: {len(labels_dict)}")
    print(f"Total de códigos únicos encontrados: {len(labels_set)}")
    
    return labels_dict, sorted(list(labels_set))


def create_label_hierarchy(labels_dict, output_file, existing_hierarchy=None):
    """
    Crear o actualizar jerarquía de labels
    """
    all_codes = set()
    for codes in labels_dict.values():
        all_codes.update(codes)
    
    if existing_hierarchy:
        with open(existing_hierarchy, 'r') as f:
            hierarchy = json.load(f)
            fine_codes = hierarchy.get('fine_codes', [])
            coarse_groups = hierarchy.get('coarse_groups', {})
    else:
        fine_codes = sorted(list(all_codes))
        coarse_groups = {
            "rhythm": [],
            "morphology": [],
            "clinical": []
        }
    
    # Asegurar que todos los códigos están en fine_codes
    for code in all_codes:
        if code not in fine_codes:
            fine_codes.append(code)
    
    fine_codes = sorted(fine_codes)
    
    hierarchy = {
        "fine_codes": fine_codes,
        "coarse_groups": coarse_groups
    }
    
    with open(output_file, 'w') as f:
        json.dump(hierarchy, f, indent=2)
    
    print(f"Jerarquía de labels guardada en {output_file}")
    print(f"Total de códigos: {len(fine_codes)}")
    
    return hierarchy


def split_dataset(labels_dict, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, seed=42):
    """
    Dividir dataset en train/val/test
    """
    import random
    random.seed(seed)
    
    files = list(labels_dict.keys())
    random.shuffle(files)
    
    total = len(files)
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)
    
    train_files = files[:train_end]
    val_files = files[train_end:val_end]
    test_files = files[val_end:]
    
    train_dict = {f: labels_dict[f] for f in train_files}
    val_dict = {f: labels_dict[f] for f in val_files}
    test_dict = {f: labels_dict[f] for f in test_files}
    
    print(f"Split: Train={len(train_dict)}, Val={len(val_dict)}, Test={len(test_dict)}")
    
    return train_dict, val_dict, test_dict


def main():
    parser = argparse.ArgumentParser(description='Preprocesar datos ECG para S²M²ECG')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Directorio con archivos WFDB')
    parser.add_argument('--output_dir', type=str, default='./processed',
                        help='Directorio de salida para archivos procesados')
    parser.add_argument('--existing_hierarchy', type=str, default=None,
                        help='Archivo JSON con jerarquía de labels existente')
    parser.add_argument('--train_ratio', type=float, default=0.7,
                        help='Ratio de datos para entrenamiento')
    parser.add_argument('--val_ratio', type=float, default=0.15,
                        help='Ratio de datos para validación')
    parser.add_argument('--test_ratio', type=float, default=0.15,
                        help='Ratio de datos para test')
    parser.add_argument('--seed', type=int, default=42,
                        help='Seed para reproducibilidad')
    
    args = parser.parse_args()
    
    # Crear directorio de salida
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Extraer labels
    print("Extrayendo labels desde archivos .hea...")
    labels_dict, unique_codes = extract_labels_from_hea(args.data_dir)
    
    # Crear jerarquía de labels
    hierarchy_file = os.path.join(args.output_dir, 'labels_hierarchy.json')
    print(f"\nCreando jerarquía de labels...")
    hierarchy = create_label_hierarchy(labels_dict, hierarchy_file, args.existing_hierarchy)
    
    # Dividir dataset
    print(f"\nDividiendo dataset...")
    train_dict, val_dict, test_dict = split_dataset(
        labels_dict, 
        args.train_ratio, 
        args.val_ratio, 
        args.test_ratio, 
        args.seed
    )
    
    # Guardar splits
    train_file = os.path.join(args.output_dir, 'train_labels.json')
    val_file = os.path.join(args.output_dir, 'val_labels.json')
    test_file = os.path.join(args.output_dir, 'test_labels.json')
    
    with open(train_file, 'w') as f:
        json.dump(train_dict, f, indent=2)
    with open(val_file, 'w') as f:
        json.dump(val_dict, f, indent=2)
    with open(test_file, 'w') as f:
        json.dump(test_dict, f, indent=2)
    
    print(f"\nArchivos guardados en {args.output_dir}:")
    print(f"  - {hierarchy_file}")
    print(f"  - {train_file}")
    print(f"  - {val_file}")
    print(f"  - {test_file}")
    
    # Estadísticas
    print(f"\nEstadísticas:")
    print(f"  Total de muestras: {len(labels_dict)}")
    print(f"  Códigos únicos: {len(unique_codes)}")
    print(f"  Train: {len(train_dict)} ({len(train_dict)/len(labels_dict)*100:.1f}%)")
    print(f"  Val: {len(val_dict)} ({len(val_dict)/len(labels_dict)*100:.1f}%)")
    print(f"  Test: {len(test_dict)} ({len(test_dict)/len(labels_dict)*100:.1f}%)")


if __name__ == '__main__':
    main()

