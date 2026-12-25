# ArielitoIA 🧠

**Modelo de lenguaje experimental entrenado desde cero, directamente desde Android/Termux.**

No carga pesos preentrenados ni llama a APIs de otros modelos. El Transformer, la retropropagación y AdamW están implementados en este repositorio con Python y NumPy. El tokenizador BPE aprende sus fusiones directamente del corpus del proyecto.

> **Estado:** v0.3 experimental. El objetivo actual es aprender ingeniería de modelos de lenguaje y mejorar progresivamente la generación de español. No se promete todavía una conversación general coherente.

## Novedades de v0.3

- Tokenizador Byte-Level BPE propio: parte de los 256 bytes UTF-8 y aprende subpalabras frecuentes.
- Los marcadores `<|user|>`, `<|assistant|>` y `<|end|>` son tokens especiales reales.
- Contexto del perfil tiny ampliado a 128 tokens.
- Pérdida calculada solamente sobre las respuestas del asistente.
- Checkpoints y datos v3 separados de los experimentos anteriores.
- Pruebas para Unicode, BPE, marcadores especiales y pipeline de datos.

## Preparar Termux

```bash
pkg update && pkg upgrade -y
pkg install python python-numpy git -y
```

Si ya tienes el repositorio:

```bash
cd ~/IA
git pull origin main
python -m unittest discover -s tests -v
```

## Entrenar v0.3 desde cero

```bash
python -m arielitoia.training --steps 3000 --batch-size 2 --preset tiny --save-every 100 --eval-every 50
```

El entrenamiento crea automáticamente:

- `tokenizer/v3_bpe.json`: fusiones aprendidas por BPE.
- `data/processed/v3_*.npy`: tokens y máscaras de entrenamiento/validación.
- `checkpoints/v3/latest.npz`: pesos actuales.
- `checkpoints/v3/step-XXXXXX.npz`: snapshots periódicos.
- `checkpoints/v3/training_log.jsonl`: métricas del entrenamiento.

Los archivos derivados y checkpoints no se suben a Git.

## Hablar con ArielitoIA

```bash
python -m arielitoia.chat
```

Para evaluar:

```bash
python -m arielitoia.evaluate --batches 30
```

## Estructura del proyecto

Consulta [ARCHITECTURE.md](ARCHITECTURE.md) para conocer el recorrido completo desde el corpus hasta la generación de respuestas.

- `data/raw/`: conversaciones originales.
- `data/processed/`: corpus convertido a IDs y máscaras.
- `arielitoia/bpe_tokenizer.py`: tokenizador BPE propio.
- `arielitoia/tokenizer.py`: tokenizador de caracteres de v0.1/v0.2.
- `arielitoia/data.py`: preparación del dataset y lotes.
- `arielitoia/config.py`: dimensiones del Transformer.
- `arielitoia/model.py`: red neuronal, atención causal y retropropagación.
- `arielitoia/optimizer.py`: optimizador AdamW.
- `arielitoia/training.py`: bucle de entrenamiento.
- `arielitoia/evaluate.py`: evaluación.
- `arielitoia/chat.py`: chat por terminal.
- `tests/`: pruebas automáticas.
- `checkpoints/`: pesos aprendidos localmente.

## Limitaciones reales

El corpus incluido contiene solo 91 conversaciones y aproximadamente 13 KB de texto. BPE ayuda a representar palabras y fragmentos con menos tokens, pero no crea conocimiento ni ejemplos nuevos. El modelo sigue siendo pequeño y puede responder de forma incoherente. Para mejorar de verdad necesitamos ampliar y revisar el corpus, evitar fugas entre entrenamiento y validación, medir ejemplos que no haya visto y aumentar la capacidad de cómputo gradualmente.

El perfil tiny usa 2 capas, 4 cabezas, dimensión 64 y contexto 128. Si el teléfono se calienta demasiado, detén el entrenamiento y deja que se enfríe.

## Principios

1. Ningún peso preentrenado.
2. Ninguna API de modelos externos.
3. Los datos deben tener origen y licencia compatibles.
4. No confundimos bajar la pérdida con aprender a conversar.
5. Probamos los cambios antes de considerarlos terminados.

## Licencia

Código bajo MIT. El corpus inicial fue escrito para este proyecto.
