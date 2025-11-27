"""
Dataset loader para señales ECG en formato WFDB
Basado en el paper S²M²ECG
"""
import os
import json
import numpy as np
import torch
from torch.utils.data import Dataset
from scipy.io import loadmat
import wfdb


class ECGDataset(Dataset):
    """
    Dataset para señales ECG multi-lead
    Lee archivos WFDB (.hea y .mat) y sus labels
    """
    def __init__(self, data_dir, labels_file, label_mapping_file=None, 
                 seq_len=2500, num_leads=12, normalize=True, 
                 augment=False, split='train'):
        """
        Args:
            data_dir: Directorio con archivos WFDB
            labels_file: Archivo JSON con mapeo de archivos a labels
            label_mapping_file: Archivo con mapeo de códigos SNOMED a índices
            seq_len: Longitud de la secuencia (default 2500 = 10s @ 250Hz o 5s @ 500Hz)
            num_leads: Número de leads (default 12)
            normalize: Si normalizar las señales
            augment: Si aplicar data augmentation
            split: 'train', 'val' o 'test'
        """
        self.data_dir = data_dir
        self.seq_len = seq_len
        self.num_leads = num_leads
        self.normalize = normalize
        self.augment = augment and (split == 'train')
        self.split = split
        
        # Cargar labels
        with open(labels_file, 'r') as f:
            self.labels_dict = json.load(f)
        
        # Cargar mapeo de códigos SNOMED a índices de clase
        if label_mapping_file:
            with open(label_mapping_file, 'r') as f:
                label_info = json.load(f)
                self.fine_codes = label_info.get('fine_codes', [])
                self.num_classes = len(self.fine_codes)
                # Crear diccionario de código a índice
                self.code_to_idx = {code: idx for idx, code in enumerate(self.fine_codes)}
        else:
            # Si no hay mapeo, crear uno dinámico basado en todos los códigos únicos
            all_codes = set()
            for labels in self.labels_dict.values():
                if isinstance(labels, list):
                    all_codes.update(labels)
            self.fine_codes = sorted(list(all_codes))
            self.num_classes = len(self.fine_codes)
            self.code_to_idx = {code: idx for idx, code in enumerate(self.fine_codes)}
        
        # Obtener lista de archivos disponibles
        self.file_list = []
        self._build_file_list()
        
        print(f"Dataset {split}: {len(self.file_list)} muestras, {self.num_classes} clases")
    
    def _build_file_list(self):
        """Construir lista de archivos WFDB disponibles"""
        if isinstance(self.labels_dict, dict):
            # Si labels_dict es un diccionario {filename: [labels]}
            for filename, labels in self.labels_dict.items():
                # filename puede ser ruta relativa o solo nombre
                base_name = os.path.splitext(filename)[0].replace('\\', '/')
                
                # Intentar diferentes rutas
                possible_paths = [
                    os.path.join(self.data_dir, f"{base_name}.hea"),
                    os.path.join(self.data_dir, f"{base_name}.mat"),
                    os.path.join(self.data_dir, base_name, f"{os.path.basename(base_name)}.hea"),
                    os.path.join(self.data_dir, base_name, f"{os.path.basename(base_name)}.mat")
                ]
                
                found = False
                for path in possible_paths:
                    if os.path.exists(path):
                        # Guardar la ruta que funciona
                        self.file_list.append(base_name)
                        found = True
                        break
                
                # Si no se encontró, intentar buscar recursivamente
                if not found:
                    for root, dirs, files in os.walk(self.data_dir):
                        search_name = os.path.basename(base_name)
                        for file in files:
                            if file.startswith(search_name) and (file.endswith('.hea') or file.endswith('.mat')):
                                rel_path = os.path.relpath(os.path.join(root, os.path.splitext(file)[0]), self.data_dir)
                                self.file_list.append(rel_path.replace('\\', '/'))
                                found = True
                                break
                        if found:
                            break
        else:
            # Si es una lista de archivos, buscar recursivamente
            for root, dirs, files in os.walk(self.data_dir):
                for file in files:
                    if file.endswith('.hea'):
                        base_name = os.path.splitext(file)[0]
                        rel_path = os.path.relpath(os.path.join(root, base_name), self.data_dir)
                        self.file_list.append(rel_path.replace('\\', '/'))
    
    def _load_signal(self, base_name):
        """
        Cargar señal ECG desde archivo WFDB
        Retorna: señal de forma (num_leads, signal_length)
        """
        # Normalizar ruta (usar / como separador)
        base_name = base_name.replace('\\', '/')
        base_path = os.path.join(self.data_dir, base_name)
        
        # Intentar cargar desde archivo .mat primero
        mat_path = f"{base_path}.mat"
        if os.path.exists(mat_path):
            try:
                mat_data = loadmat(mat_path)
                # Buscar la señal en el diccionario matlab
                for key in mat_data.keys():
                    if not key.startswith('__'):
                        signal = mat_data[key]
                        if signal.ndim == 2:
                            # Asegurar que es (num_leads, length)
                            if signal.shape[0] > signal.shape[1]:
                                signal = signal.T
                            return signal.astype(np.float32)
            except Exception as e:
                pass  # Intentar siguiente método
        
        # Si no funciona .mat, intentar con wfdb
        try:
            # Intentar ruta directa primero
            if os.path.exists(f"{base_path}.hea") or os.path.exists(f"{base_path}.dat"):
                record = wfdb.rdrecord(base_path)
            else:
                # Buscar recursivamente
                for root, dirs, files in os.walk(self.data_dir):
                    search_name = os.path.basename(base_name)
                    for file in files:
                        if file.startswith(search_name) and file.endswith('.hea'):
                            record_path = os.path.join(root, os.path.splitext(file)[0])
                            record = wfdb.rdrecord(record_path)
                            break
                    else:
                        continue
                    break
                else:
                    return None
            
            signal = record.p_signal.T  # Transponer a (num_leads, length)
            
            # Si hay menos de 12 leads, pad con ceros
            if signal.shape[0] < self.num_leads:
                padded = np.zeros((self.num_leads, signal.shape[1]), dtype=np.float32)
                padded[:signal.shape[0], :] = signal
                signal = padded
            elif signal.shape[0] > self.num_leads:
                signal = signal[:self.num_leads, :]
            
            return signal.astype(np.float32)
        except Exception as e:
            return None
    
    def _normalize_signal(self, signal):
        """Normalizar señal por lead"""
        normalized = signal.copy()
        for i in range(signal.shape[0]):
            lead = signal[i, :]
            if np.std(lead) > 1e-6:  # Evitar división por cero
                normalized[i, :] = (lead - np.mean(lead)) / np.std(lead)
            else:
                normalized[i, :] = lead - np.mean(lead)
        return normalized
    
    def _resample_to_length(self, signal, target_length):
        """Redimensionar señal a longitud objetivo"""
        current_length = signal.shape[1]
        if current_length == target_length:
            return signal
        elif current_length > target_length:
            # Recortar
            start_idx = (current_length - target_length) // 2
            return signal[:, start_idx:start_idx + target_length]
        else:
            # Interpolar (padding circular o repetir)
            repeats = (target_length // current_length) + 1
            repeated = np.tile(signal, (1, repeats))
            start_idx = (repeated.shape[1] - target_length) // 2
            return repeated[:, start_idx:start_idx + target_length]
    
    def _apply_augmentation(self, signal):
        """Aplicar data augmentation (solo en entrenamiento)"""
        if not self.augment:
            return signal
        
        # Augmentación aleatoria con probabilidad 0.5
        if np.random.rand() < 0.5:
            # Ruido gaussiano
            noise = np.random.normal(0, 0.01, signal.shape)
            signal = signal + noise
        
        if np.random.rand() < 0.3:
            # Escalamiento aleatorio por lead
            for i in range(signal.shape[0]):
                scale = np.random.uniform(0.9, 1.1)
                signal[i, :] = signal[i, :] * scale
        
        return signal
    
    def _labels_to_multi_hot(self, labels):
        """Convertir lista de códigos SNOMED a vector multi-hot"""
        multi_hot = np.zeros(self.num_classes, dtype=np.float32)
        if isinstance(labels, str):
            labels = labels.split(',')
        elif isinstance(labels, list):
            pass
        else:
            return multi_hot
        
        for code in labels:
            code = code.strip()
            if code in self.code_to_idx:
                multi_hot[self.code_to_idx[code]] = 1.0
        
        return multi_hot
    
    def __len__(self):
        return len(self.file_list)
    
    def __getitem__(self, idx):
        base_name = self.file_list[idx]
        
        # Cargar señal
        signal = self._load_signal(base_name)
        if signal is None:
            # Si falla, retornar señal de ceros
            signal = np.zeros((self.num_leads, self.seq_len), dtype=np.float32)
        else:
            # Redimensionar a seq_len
            signal = self._resample_to_length(signal, self.seq_len)
        
        # Normalizar
        if self.normalize:
            signal = self._normalize_signal(signal)
        
        # Augmentación
        signal = self._apply_augmentation(signal)
        
        # Convertir a tensor: (num_leads, seq_len)
        signal_tensor = torch.FloatTensor(signal)
        
        # Cargar labels
        if base_name in self.labels_dict:
            labels = self.labels_dict[base_name]
        else:
            labels = []
        
        # Convertir labels a multi-hot vector
        label_vector = self._labels_to_multi_hot(labels)
        label_tensor = torch.FloatTensor(label_vector)
        
        return signal_tensor, label_tensor, base_name

