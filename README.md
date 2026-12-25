# ArielitoIA 🧠

Modelo de lenguaje experimental entrenado desde cero con Python y NumPy. No usa pesos preentrenados ni APIs de modelos externos.

> Estado: v0.5 experimental. Se amplía la arquitectura y se incorpora un corpus de instrucciones en español con licencia declarada. Esto no garantiza conversación coherente: el entrenamiento real y la evaluación deben demostrarlo.

## v0.5: qué cambia

- Arquitectura phone-small: 4 capas, 8 cabezas, dimensión 128 y contexto 256.
- Vocabulario BPE de 512 tokens por defecto.
- Corpus conversacional SFT-General-Spanish-50K: hasta 50.413 registros sintéticos originales en español, con splits train/validation/test separados.
- Solo train se usa para entrenar; el split test se conserva para evaluación externa.
- Máscara de pérdida en respuestas del asistente.
- Entrenamiento balanceado entre conocimiento y conversación.
- Chat multi-turno: conserva contexto anterior dentro de la ventana de 256 tokens.
- Memoria local explícita, controlada por el usuario con /guardar, /memoria y /olvidar.
- Evaluador separado para el split test no utilizado durante el entrenamiento.

## Descargar y preparar conversaciones

Desde la raíz del repositorio:

```bash
python scripts/download_conversations_v5.py
```

El dataset completo ocupa aproximadamente 135 MB. El script descarga los tres splits, crea archivos de texto para el modelo y un manifiesto de atribución. Si ya existen los archivos descargados, los reutiliza. Para forzar una descarga nueva:

```bash
python scripts/download_conversations_v5.py --force
```

Fuente: [SFT-General-Spanish-50K](https://huggingface.co/datasets/OysterCoreAI/SFT-General-Spanish-50K), licencia CC BY 4.0. Atribución: autores de SFT-General-Spanish-50K. Es un corpus sintético editorial, no conversaciones reales extraídas de Reddit o X. Revisa la tarjeta del dataset y conserva la atribución si redistribuyes derivados.

El corpus de conocimiento v0.4 también debe estar descargado en data/raw/v4_corpus.jsonl.

### Añadir conversaciones multi-turno (recomendado)

```bash
python scripts/download_multiturn_soc_v5.py
```

Este recurso añade hasta 1.181 diálogos multi-turno sintéticos en español. Está publicado bajo CC BY 4.0. Las conversaciones proceden de personajes ficticios y fueron traducidas al español; sirven como complemento de contexto, no como sustituto de conversaciones reales. Si el archivo existe, training_v5.py lo mezcla automáticamente con el split train principal. Fuente y atribución: [SOC-2508-MULTI](https://huggingface.co/datasets/marcodsn/SOC-2508-MULTI).

## Preparar el dataset v0.5

```bash
python -m arielitoia.training_v5 --prepare-only
```

Revisa data/processed_v5/v5_dataset_report.json. Comprueba especialmente que chat_train y chat_val tengan cientos de miles o millones de objetivos de pérdida y que los splits no estén vacíos.

## Entrenar

Primera ejecución recomendada:

```bash
python -m arielitoia.training_v5 --steps 2500 --batch-size 1 --eval-every 100
```

La arquitectura será más lenta que v0.4, especialmente en Android. Haz una prueba corta primero si el teléfono se calienta o se queda sin memoria:

```bash
python -m arielitoia.training_v5 --steps 20 --batch-size 1 --eval-every 10
```

Los checkpoints se guardan en checkpoints/v5/. Se entrena desde pesos aleatorios; no se reutiliza el checkpoint v0.4.

Si Termux se cierra o necesitas continuar más tarde, reanuda desde el último checkpoint guardado (la última evaluación completada):

```bash
python -m arielitoia.training_v5 --steps 2500 --batch-size 1 --eval-every 100 --resume checkpoints/v5/latest.npz
```

El checkpoint conserva también los estados del optimizador AdamW. El número de pasos indicado es el total objetivo, no pasos adicionales.

## Evaluación y chat

```bash
python -m arielitoia.evaluate_v5 --batches 50
python -m arielitoia.chat_v5
```

Comandos dentro del chat:

- /guardar texto: añade una nota a la memoria local.
- /memoria: muestra las notas guardadas.
- /olvidar: borra la memoria local.
- /reiniciar: limpia el historial de la sesión.
- /salir: termina el chat.

La memoria es un archivo local que el programa vuelve a incluir como contexto; no es una memoria neuronal ni un sistema automático de recuperación semántica. El historial de conversación solo dura durante esa sesión.

El evaluador calcula pérdida en el split test reservado. También hay que probar manualmente generación y coherencia: una pérdida menor no demuestra por sí sola que el modelo responda bien.

## Fuentes investigadas y decisión de uso

- SFT-General-Spanish-50K: 50.413 ejemplos declarados, licencia CC BY 4.0; integrado en v0.5.
- SOC-2508-MULTI: 1.181 diálogos multi-turno sintéticos en español, licencia CC BY 4.0; integración opcional mediante script.
- Maria Silvia v1: corpus centrado en español cubano, licencia CC0, pero el repositorio solicita aceptar condiciones y compartir datos de cuenta antes de descargar. No se descarga automáticamente; cada usuario debe revisar y aceptar sus condiciones.
- esCorpiusDialog: corpus multilingüe con millones de estructuras de diálogo y partes de Reddit/foros, pero las partes de foros están deshidratadas: se publican IDs y estructura, no texto ni nombres de usuario. Reconstruir texto exige respetar los términos de cada plataforma.
- Corpus español de Reddit de 2019: se localizó una colección anunciada con más de dos millones de conversaciones, pero no se confirmó una licencia clara que autorice redistribución y entrenamiento. No se integra hasta verificar derechos.
- Datos de X/Twitter: muchos conjuntos contienen solo IDs y exigen recuperar publicaciones mediante API y condiciones de la plataforma. No se hará scraping indiscriminado de conversaciones personales.

No se deben incorporar conversaciones privadas, datos personales ni publicaciones cuyo permiso de uso no esté claro.

## Limitaciones

El modelo sigue siendo pequeño comparado con modelos modernos. 4 capas, 8 cabezas y 128 dimensiones son una mejora experimental, no una equivalencia con un LLM grande. El corpus sintético puede contener patrones repetitivos o errores. La arquitectura NumPy de referencia prioriza transparencia y aprendizaje, no velocidad de producción.

## Desarrollo anterior

La rama v0.4 conserva el modelo de 2 capas, 4 cabezas y dimensión 64, con su pipeline y checkpoints separados. La rama main no se modifica.

## Principios

1. Sin pesos preentrenados.
2. Sin APIs de modelos externos.
3. Licencias y procedencia documentadas.
4. Splits de evaluación que no entrenan.
5. La coherencia se mide con ejemplos nuevos, no solo con pérdida de entrenamiento.

## Licencia del código

Código del proyecto bajo MIT. Los datasets descargados conservan sus licencias originales y atribuciones.
