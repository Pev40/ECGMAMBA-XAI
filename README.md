# S²M²ECG: Spatio-Temporal bi-DIRECTIONAL State Space Model Enabled Multi-branch Mamba for ECG

Implementación del modelo S²M²ECG basado en el paper: 
**"S²M²ECG: Spatio-Temporal bi-DIRECTIONAL State Space Model Enabled Multi-branch Mamba for ECG"**

## Estructura del Proyecto

```
Codigo/
├── model/
│   └── model.py          # Definición del modelo S²M²ECG
├── dataset.py            # Dataset loader para señales ECG
├── preprocess.py         # Script de preprocesamiento de datos
├── train.py              # Script de entrenamiento
├── utils.py              # Utilidades auxiliares
├── requirements.txt      # Dependencias
└── datos/                # Datos ECG en formato WFDB
```

## Instalación

1. Crear entorno virtual (recomendado):
```bash
python -m venv venv
source venv/bin/activate  # En Windows: venv\Scripts\activate
```

2. Instalar dependencias:
```bash
pip install -r requirements.txt
```

**Nota**: Para instalar PyTorch con soporte CUDA, usar el comando apropiado según tu versión de CUDA:
```bash
# CUDA 12.1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# CUDA 11.8
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

3. Instalar mamba-ssm:
```bash
pip install mamba-ssm
```

## Uso

### 1. Preprocesamiento de Datos

Primero, preprocesar los datos ECG para extraer labels y crear los splits:

```bash
python preprocess.py \
    --data_dir datos/12Large/WFDBRecords \
    --output_dir processed \
    --train_ratio 0.7 \
    --val_ratio 0.15 \
    --test_ratio 0.15 \
    --seed 42
```

Esto generará:
- `processed/labels_hierarchy.json`: Jerarquía de códigos SNOMED
- `processed/train_labels.json`: Labels de entrenamiento
- `processed/val_labels.json`: Labels de validación
- `processed/test_labels.json`: Labels de test

### 2. Entrenamiento

Entrenar el modelo:

```bash
python train.py \
    --data_dir datos/12Large/WFDBRecords \
    --processed_dir processed \
    --train_labels processed/train_labels.json \
    --val_labels processed/val_labels.json \
    --hierarchy_file processed/labels_hierarchy.json \
    --seq_len 2500 \
    --num_leads 12 \
    --patch_size 25 \
    --d_model 192 \
    --n_layers 12 \
    --batch_size 32 \
    --learning_rate 1e-4 \
    --num_epochs 100 \
    --device cuda \
    --augment
```

### 3. Parámetros Principales

**Modelo:**
- `seq_len`: Longitud de secuencia (2500 = 10s @ 250Hz o 5s @ 500Hz)
- `num_leads`: Número de leads ECG (12)
- `patch_size`: Tamaño de patch para segmentación (25)
- `d_model`: Dimensión del modelo (192)
- `n_layers`: Número de capas del encoder (12)
- `d_state`: Estado de Mamba (16)
- `d_conv`: Kernel de convolución (4)
- `expand`: Factor de expansión (2)

**Entrenamiento:**
- `batch_size`: Tamaño de batch (32-128)
- `learning_rate`: Learning rate inicial (1e-4)
- `num_epochs`: Número de épocas (100)
- `warmup_epochs`: Épocas de warmup (5)
- `weight_decay`: Regularización L2 (1e-5)

## Características del Modelo

- **Arquitectura Multi-branch**: Cada lead ECG tiene su propio encoder bidireccional
- **State Space Models (Mamba)**: Procesamiento eficiente con complejidad lineal
- **Fusión Espacio-Temporal**: Módulo de fusión de leads con atención Squeeze-and-Excitation
- **Bidireccional**: Procesamiento forward y backward para capturar dependencias temporales

## Datos

Los datos deben estar en formato WFDB con:
- Archivos `.hea`: Headers con metadata y diagnósticos
- Archivos `.mat` o `.dat`: Señales ECG

Los diagnósticos se extraen del campo `#Dx:` en los archivos `.hea` usando códigos SNOMED CT.

## Métricas

El modelo evalúa:
- **Exactitud Exacta**: Porcentaje de muestras con todas las clases correctas
- **Exactitud por Clase**: Exactitud promedio sobre todas las clases
- **F1 Macro**: F1-score promedio sobre todas las clases
- **Precisión y Recall**: Por clase

## Checkpoints

Los checkpoints se guardan en `./checkpoints/`:
- `last_checkpoint.pth`: Última época
- `best_model.pth`: Mejor modelo según F1 en validación

## Visualización

Usar TensorBoard para visualizar el entrenamiento:

```bash
tensorboard --logdir logs
```

## Referencias

Paper original: "S²M²ECG: Spatio-Temporal bi-DIRECTIONAL State Space Model Enabled Multi-branch Mamba for ECG"

## Licencia

[Especificar licencia si corresponde]







# ECGMAMBA-XAI
