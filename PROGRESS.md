# Hoja de ruta ArielitoIA

## v0.1 — Ciclo básico
- [x] Tokenizador de caracteres.
- [x] Transformer decoder-only causal.
- [x] Retropropagación NumPy.
- [x] AdamW y checkpoints.
- [x] Primer entrenamiento en Android.

## v0.2 — Máscara de respuestas
- [x] Entrenar la pérdida solo sobre respuestas del asistente.
- [x] Separar entrenamiento y validación.
- [x] Checkpoints independientes.

## v0.3 — Mejor representación del español
- [x] Tokenizador Byte-Level BPE propio.
- [x] Marcadores de rol como tokens especiales.
- [x] Ventana de contexto tiny de 128 tokens.
- [x] Pruebas de Unicode, merges y marcadores.
- [x] Pipeline y checkpoints separados.
- [ ] Ejecutar pruebas en Termux.
- [ ] Entrenar y comparar ejemplos generados.
- [ ] Ampliar corpus de forma curada y con licencia clara.
- [ ] Guardar y restaurar el estado completo de AdamW.
- [ ] Elegir checkpoint según validación, no solo el último.

## v0.4 — Calidad conversacional
- [ ] Dataset mayor, equilibrado y revisado.
- [ ] Dataset de prueba independiente.
- [ ] Evaluación de respuestas con prompts no vistos.
- [ ] Entrenamiento por conversaciones completas y contexto multi-turno.
- [ ] Scheduler de learning rate y acumulación de gradientes.
- [ ] Experimentos de tamaño de modelo con medición de RAM/temperatura.

## v0.5 — Aplicaciones
- [ ] Interfaz de escritorio.
- [ ] Interfaz Android.
- [ ] Historial local y memoria explícita con consentimiento.
- [ ] Importar/exportar checkpoints.
