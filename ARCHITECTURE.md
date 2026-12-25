# Cómo está construido ArielitoIA

ArielitoIA es un modelo de lenguaje pequeño implementado desde cero con Python y NumPy. No carga pesos preentrenados ni llama a APIs de otros modelos.

## Flujo completo

```text
data/raw/conversations.txt
        |
        v
arielitoia/data.py  ---- divide conversaciones en train/validación
        |
        v
arielitoia/bpe_tokenizer.py ---- aprende subpalabras BPE del corpus
        |
        v
data/processed/v3_*.npy ---- IDs de tokens + máscara de respuestas
        |
        v
arielitoia/config.py ---- tamaño del vocabulario y arquitectura
        |
        v
arielitoia/model.py ---- Transformer + forward + retropropagación
        |
        v
arielitoia/optimizer.py ---- AdamW actualiza los parámetros
        |
        v
checkpoints/v3/latest.npz ---- pesos aprendidos
        |
        v
arielitoia/chat.py ---- genera una respuesta token a token
```

## Carpetas y archivos

- `data/raw/`: conversaciones originales que usamos como ejemplos.
- `data/processed/`: arrays NumPy derivados del corpus; se pueden regenerar.
- `arielitoia/bpe_tokenizer.py`: aprende a combinar bytes frecuentes en subpalabras.
- `arielitoia/tokenizer.py`: tokenizador de caracteres de la versión anterior.
- `arielitoia/data.py`: lee conversaciones, separa train/validación y construye lotes.
- `arielitoia/config.py`: define dimensiones, capas, cabezas y longitud de contexto.
- `arielitoia/model.py`: contiene las operaciones matemáticas de la red neuronal.
- `arielitoia/optimizer.py`: implementa AdamW y clipping de gradientes.
- `arielitoia/training.py`: coordina el entrenamiento y guarda checkpoints.
- `arielitoia/chat.py`: carga tokenizer + checkpoint y genera texto.
- `arielitoia/evaluate.py`: mide la pérdida en datos de validación.
- `tests/`: pruebas para detectar errores matemáticos y de datos.
- `checkpoints/`: pesos entrenados; no deben subirse al repositorio.

## Qué ocurre dentro del Transformer

1. **Tokenización:** el texto UTF-8 se convierte en bytes. BPE aprende fusiones frecuentes como fragmentos de palabras. Los tokens especiales identifican usuario, asistente y final de turno.
2. **Embeddings:** cada ID se convierte en un vector numérico y recibe información de posición.
3. **Atención causal:** cada posición puede consultar el contexto anterior, nunca los tokens futuros.
4. **MLP:** transforma las representaciones para aprender patrones más complejos.
5. **Predicción:** una capa final produce puntuaciones para cada token del vocabulario.
6. **Pérdida:** se compara la predicción con el siguiente token correcto. La máscara hace que solo cuenten las respuestas del asistente.
7. **Retropropagación:** se calculan gradientes para saber cómo cambiar cada parámetro.
8. **AdamW:** actualiza los pesos para reducir la pérdida.
9. **Generación:** el modelo predice un token, lo añade al contexto y repite el proceso.

## Qué significa entrenar desde cero

Los parámetros del Transformer empiezan con valores aleatorios. El tokenizador BPE también aprende sus fusiones a partir del corpus de este proyecto. NumPy aporta operaciones numéricas, no conocimiento lingüístico.

## Límite actual

La v0.3 mejora la representación de texto, pero no convierte automáticamente el modelo en un asistente competente. El corpus actual tiene solo 91 conversaciones y unos 13 KB de texto. Para conseguir diálogo general hacen falta muchos más ejemplos de calidad, una evaluación separada y bastante más capacidad de cómputo. Un móvil puede servir para aprender y experimentar, pero no es realista esperar entrenar allí un modelo comparable a los asistentes comerciales.
