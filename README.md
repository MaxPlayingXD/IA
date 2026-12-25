# ArielitoIA 🧠

**Un modelo de lenguaje experimental entrenado desde cero, directamente desde Android/Termux.**

ArielitoIA no llama a una API de IA y no carga pesos de modelos preentrenados. La arquitectura Transformer decoder-only, la inicialización aleatoria, la atención causal, la función de pérdida, la retropropagación y AdamW están implementados en este repositorio usando operaciones NumPy.

> **Estado:** prototipo educativo v0.2. El primer objetivo es demostrar un ciclo real de entrenamiento e inferencia, no competir con asistentes grandes. Con el pequeño corpus incluido, las respuestas pueden ser repetitivas o incoherentes.

## Qué incluye

- Transformer decoder-only causal con embeddings, positional embeddings, multi-head self-attention, MLP GELU, LayerNorm y conexiones residuales.
- Retropropagación explícita implementada con NumPy.
- Inicialización aleatoria de todos los pesos: no hay pesos preentrenados.
- Tokenizador de caracteres propio con marcadores `<|user|>`, `<|assistant|>` y `<|end|>`.
- Entrenador con AdamW, clipping de gradientes y checkpoints.
- En v0.2, la pérdida se calcula solo sobre el texto de respuesta del asistente; los mensajes del usuario aportan contexto, pero no son objetivos de generación.
- Generación autoregresiva y chat local por terminal.
- Pruebas unitarias de formas, gradientes, actualización de parámetros y guardado/carga.

## 1. Preparar Termux

En Termux ejecuta:

```bash
pkg update && pkg upgrade -y
pkg install python python-numpy git -y
```

Clona el proyecto:

```bash
git clone https://github.com/MaxPlayingXD/IA.git
cd IA
```

Comprueba el teléfono y NumPy:

```bash
python scripts/diagnose.py
```

Si NumPy no se puede importar, en Termux instala el paquete del repositorio (`pkg install python-numpy`). Se evita depender de PyTorch, cuya instalación nativa puede ser complicada en Android.

## 2. Ejecutar pruebas

```bash
python -m unittest discover -s tests -v
```

Las pruebas verifican la implementación matemática básica, no demuestran que el modelo ya tenga habilidades conversacionales.

## 3. Entrenar desde cero

Entrenamiento inicial conservador para teléfono:

```bash
python -m arielitoia.training --steps 1500 --batch-size 2 --preset tiny
```

Perfil mayor (solo si el teléfono tiene RAM, almacenamiento y refrigeración suficientes):

```bash
python -m arielitoia.training --steps 500 --batch-size 2 --preset small
```

El perfil `tiny` usa 2 capas, 4 cabezas, dimensión 64 y contexto 96. El perfil `small` usa 4 capas, 4 cabezas, dimensión 128 y contexto 128. Se empieza en `tiny` para medir primero el rendimiento y el consumo real del dispositivo.

Se crean:

- `tokenizer/v2_vocabulary.json`: vocabulario aprendido de los textos suministrados.
- `data/processed/tokens.npy`: corpus tokenizado.
- `checkpoints/v2/latest.npz`: pesos del modelo v0.2 entrenado.
- `checkpoints/step-XXXXXX.npz`: checkpoint por etapa.
- `training_log.jsonl`: pérdida y norma de gradientes.

Los checkpoints y datos derivados están excluidos de Git para no subir archivos pesados. El preparador separa conversaciones de entrenamiento y validación de forma reproducible.

Para continuar desde el último checkpoint (con estado nuevo del optimizador en esta versión):

```bash
python -m arielitoia.training --steps 500 --resume
```

## 4. Conversar con ArielitoIA

Después de entrenar:

```bash
python -m arielitoia.chat --checkpoint checkpoints/v2/latest.npz --tokenizer tokenizer/v2_vocabulary.json
```

Escribe mensajes y termina con `/salir`.

## 5. Evaluar

```bash
python -m arielitoia.evaluate --batches 20
```

Compara la pérdida de validación a lo largo de diferentes experimentos. El checkpoint v0.2 se guarda en una carpeta separada para no sobrescribir el experimento v0.1. En esta versión el optimizador AdamW se reinicia al reanudar; guardar su estado completo queda pendiente.

## Arquitectura y limitaciones

La versión 0.2 conserva un tokenizador de caracteres propio: cada carácter individual es un token, y los marcadores de rol son tokens especiales. Es simple y permite construir el sistema sin vocabularios externos, pero consume más contexto que un tokenizador subword.

El corpus incluido es pequeño y sirve como semilla técnica para validar el entrenamiento. No contiene suficiente información para aprender conocimiento general ni razonamiento amplio. Para mejorar el modelo hará falta un conjunto de datos mucho mayor, con licencia adecuada, limpieza y evaluación.

El entrenamiento en un móvil puede ser lento. Empieza con pocos pasos (`--steps 20`) para medir tiempos y temperatura. Mantén el teléfono ventilado y evita dejarlo entrenando si se calienta demasiado. No hay garantía de que el modelo pequeño pueda producir respuestas útiles al primer intento.

## Principios del proyecto

1. Ningún peso preentrenado.
2. Ninguna API de modelos externos.
3. Los ejemplos de entrenamiento deben ser verificables y con licencia compatible.
4. No se afirmará que el modelo aprendió algo sin revisar métricas y ejemplos generados.
5. Cada cambio importante se probará antes de guardarse.

## Licencia

Código bajo MIT. Los ejemplos iniciales de `data/raw/conversations.txt` son un corpus pequeño escrito para este proyecto.
