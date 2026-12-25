# Hoja de ruta ArielitoIA

## v0.1 — Ciclo básico desde cero
- [x] Tokenizador de caracteres propio.
- [x] Transformer decoder-only causal.
- [x] Retropropagación NumPy explícita.
- [x] AdamW y clipping de gradientes.
- [x] Preparación de corpus y lotes aleatorios.
- [x] Guardado/carga de checkpoints.
- [x] Generación autoregresiva.
- [x] Pruebas unitarias iniciales.
- [x] Primer entrenamiento real en Android.

## v0.2 — Aprender a responder
- [x] Máscara de pérdida para entrenar solo el texto del asistente.
- [x] Los mensajes del usuario se conservan como contexto.
- [x] Métrica de validación solo sobre respuestas.
- [x] Checkpoints separados de v0.1.
- [x] Pruebas de máscara y gradientes.
- [ ] Validar entrenamiento prolongado en Android.
- [ ] Ampliar el corpus con datos revisados y con licencia compatible.
- [ ] Guardar/restaurar el estado completo de AdamW.

## v0.3 — Mejor calidad lingüística
- [ ] Tokenizador subword propio (BPE) con pruebas.
- [ ] Corpus conversacional más amplio y curado.
- [ ] Separación train/validation/test sin fugas.
- [ ] Scheduler y acumulación de gradientes.
- [ ] Métricas de perplexity y muestras periódicas.

## v0.4 — Aplicación multiplataforma
- [ ] Interfaz de escritorio.
- [ ] Interfaz Android.
- [ ] Historial y memoria explícita con consentimiento.
- [ ] Exportar/importar checkpoints.
