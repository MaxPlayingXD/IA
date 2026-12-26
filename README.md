# ArielitoIA 🧠

Modelo de lenguaje experimental entrenado desde cero. No utiliza pesos preentrenados ni APIs de modelos externos.

> v0.6 añade un backend PyTorch para aprovechar GPU NVIDIA en Google Colab. El entrenamiento real y la evaluación siguen siendo necesarios para determinar la calidad de sus respuestas.

## v0.6 — entrenamiento en Google Colab

**La forma recomendada de entrenar desde Android es abrir el cuaderno de Colab:**

[![Abrir en Google Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MaxPlayingXD/IA/blob/v0.6/colab/ArielitoIA_v06_GPU.ipynb)

También puedes [abrir el cuaderno en GitHub](colab/ArielitoIA_v06_GPU.ipynb).

1. Abre el cuaderno con Google Colab e inicia sesión.
2. En *Entorno de ejecución → Cambiar tipo de entorno de ejecución*, selecciona GPU.
3. Ejecuta las celdas de arriba hacia abajo.
4. Autoriza el acceso a Google Drive. Los corpus, tokenizador y checkpoints se guardan en `MyDrive/ArielitoIA-v06`.
5. Si la sesión gratuita se interrumpe, vuelve a abrir el cuaderno y ejecuta las celdas. La celda de entrenamiento detecta `latest.pt` y reanuda desde el último checkpoint.

Colab gratuito no garantiza disponibilidad de GPU ni una duración fija de sesión. Si no aparece una GPU, espera o vuelve a intentarlo más tarde. No ejecutes el entrenamiento en CPU desde el teléfono.

### Arquitectura v0.6

- 4 capas Transformer.
- 8 cabezas de atención.
- Dimensión de embeddings 128.
- Contexto de 256 tokens.
- Vocabulario BPE entrenado desde los corpus.
- Atención causal con SDPA cuando está disponible.
- Mixed precision FP16 y GradScaler en CUDA.
- AdamW, clipping de gradiente, warmup y decay coseno.
- Validación separada de conocimiento y conversación.
- Checkpoints `best.pt` y `latest.pt`, con estado del optimizador y scaler.

El modelo se inicializa desde pesos aleatorios. No se importan pesos de v0.5 ni de ningún modelo externo.

### Ejecución manual en Colab

Colab ya suele incluir PyTorch y CUDA. Comprueba el acelerador:

```python
import torch
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "Sin GPU")
```

Después de descargar/preparar los corpus, puedes entrenar:

```bash
python -m arielitoia.training_v6 --steps 2000 --batch-size 4 --eval-every 100 --device cuda
```

Para reanudar:

```bash
python -m arielitoia.training_v6 --steps 2000 --batch-size 4 --eval-every 100 --device cuda --resume checkpoints/v6/latest.pt
```

El número de pasos es el total objetivo, no una cantidad adicional.

### Datos requeridos

El cuaderno descarga automáticamente:

- Corpus de conocimiento v0.4 (Project Gutenberg, Wikipedia y Wikisource).
- SFT-General-Spanish-50K: splits train, validation y test. Solo train se utiliza para entrenamiento.
- SOC-2508-MULTI: diálogos sintéticos multi-turno opcionales.

Los archivos se conservan en Google Drive. Revisa las licencias y atribuciones en los manifiestos descargados. No se incluyen conversaciones privadas ni datos de Reddit/X sin permisos claros.

## Versiones anteriores

- v0.5: implementación educativa NumPy, memoria local y pipeline conversacional.
- v0.4: Transformer NumPy de 2 capas, 4 cabezas y dimensión 64.
- `main`: se mantiene separada; no se modifica desde esta rama.

## Principios

1. Entrenar desde cero, sin pesos preentrenados.
2. No depender de APIs de modelos externos.
3. Respetar licencias y procedencia de los corpus.
4. Mantener validation y test fuera del entrenamiento.
5. Medir calidad con preguntas nuevas y revisión de respuestas, no solo con loss.

## Licencia del código

Código del proyecto bajo MIT. Los datasets descargados conservan sus licencias originales y atribuciones.
