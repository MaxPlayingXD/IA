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
- [ ] Validación prolongada en Android real.
- [ ] Medición de tiempo y RAM en el dispositivo del usuario.

## v0.2 — Mejoras de entrenamiento
- [ ] División reproducible train/validation/test.
- [ ] Guardar/restaurar estado completo del optimizador.
- [ ] Acumulación de gradientes y scheduler.
- [ ] Dataset ampliado y documentado con procedencia/licencia.
- [ ] Métricas de perplexity y muestras periódicas.

## v0.3 — Calidad del lenguaje
- [ ] Tokenizador subword propio (BPE) con pruebas.
- [ ] Más datos conversacionales curados.
- [ ] Fine-tuning conversacional separado del preentrenamiento.
- [ ] Mejor estrategia de muestreo y repetición.

## v0.4 — Aplicación Android
- [ ] Interfaz web local.
- [ ] Historial y memoria explícita con consentimiento.
- [ ] Exportar/importar checkpoints.
