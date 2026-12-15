# Tercera lectura de disparos secundarios H90

Prerregistro v1. Hipótesis de laboratorio exclusivamente sintético. Si Turbo y
Parakeet discrepan, Qwen3 ASR 0,6B int8 sin pistas podría corroborar algunas
lecturas correctas de Turbo. Los motores reciben el mismo audio y pueden
compartir errores. Dos transcripciones coincidentes no prueban intención,
autorización, vigencia, ni ejecución.

## Entradas fijadas

- Procesar por separado los 112 recortes de `tune`, 185 de `guard` y 152 de
  `holdout`. No consultar otro banco ni ajustar reglas sobre los controles o
  la reserva. Estas voces sintéticas ya participaron en otros estudios.
- Usar H90 de `a332f34e` con umbrales 0,40 y 0,90 y la primera lectura de Turbo
  FP16, haz 5. Nunca votar con la relectura de 320 ms. Usar Parakeet original.
  El tipo 5 es secundario y por sí solo no identifica qué detector lo propuso.
- Qwen proviene de `recognize.py` en `f94715d4`, CPU de dos hilos, sin pistas,
  relleno, VAD ni confianza inventada. Verificar la grilla completa, SHA-256,
  orden y multiplicidad, metadatos, cada WAV, coordenadas y el PCM F32LE
  reconstruido. La huella SHA-256 del inventario de pesos y tokenizer es
  `d09690ea73f57ad10a67a6f6c3c168a0006223e1a64398a1d68fc1c6cb16ebf9`.
  El inventario se comprueba también antes y después de ejecutar Qwen por
  separado. El JSON de reconocimiento no certifica qué pesos cargó el proceso.
- Las etiquetas, palabras esperadas y recibos se usan solo al evaluar. No se
  eligen soluciones en función del nombre del caso, la voz o el acierto.

## Comparación congelada

1. Comparar todas las palabras como en `nexa_nlu::normalize::words`. Pasar a
   minúsculas, descomponer NFD, sacar marcas y separar por puntuación conservando
   alfanuméricos y guion bajo. No expandir cifras, convertir alias, unir frases
   ni completar el nombre o el verbo. Informar también igualdad byte a byte.
   En todo recorte secundario medir acuerdo no vacío de cada verificador con
   Turbo. Distinguir discrepancia de la ausencia de palabras en Parakeet.
2. Cuantificar ganancias y pérdidas al sustituir hipotéticamente al verificador
   en todos los secundarios. Separar solicitudes exactas, acciones, preguntas
   y controles, nombre inicial, negaciones y polaridad. Informar recortes y
   solicitudes distintas, incluso WAV sin publicación. Un acuerdo de texto
   es un techo acústico, no una acción. Medir demora y CPU del Qwen ya
   ejecutado por separado, en todos los recortes y en las discrepancias.
3. El único cambio permitido para el simulador es copiar literalmente Qwen en
   `shadow`. Los dos brazos conservan todas las demás columnas, incluidas la
   primera lectura de Turbo, su confianza y el resto de sus hipótesis.
   Requieren un vínculo comprobado de H90 con la traza más nueva, sin
   inventar silencio ni estados de voz. Sin ese vínculo solo se mide texto.
4. El brazo **optimista** explora el límite de ignorar una discrepancia de
   Parakeet. Requiere tipo 5, Parakeet no vacío y diferente, Turbo y Qwen con
   lista completa de palabras idéntica, comenzando exactamente por Nexa y con
   cuerpo. Puede ocultar advertencias del verificador original. Se excluye de
   toda decisión de continuación.
5. El brazo **estricto** añade tres superficies explícitas de imperativo local
   de luz con Nexa inicial, idéntico verbo y destino. Solo permite variar
   cortesía y presencia del artículo. Se abstiene ante contexto adicional,
   preguntas, citas, negaciones, otras intenciones, corte inicial en cualquiera
   de las capturas, competencia o cola distinta de `quiet`. Exige RMS positivo,
   puntuación al menos 0,60 y los límites conservadores de Turbo para
   secundarios. Como pantalla de tiempo exige que la duración completa del
   recorte más las demoras de Parakeet, Turbo y Qwen y una reserva de 2600 ms
   sumen menos de 10 s. Es una estimación serial con duraciones históricas.
   El reloj del simulador no inyecta esta espera ni modela colas reales.
6. Comparar, sin ejecutar servicios desde este programa, recibos de la misma
   versión del simulador con concurrencia uno y sin propuesta del modelo
   local. Usar como control las lecturas originales del vínculo. Evaluar cada
   pedido completo, sus efectos y la respuesta. Exigir más pedidos correctos
   en ajuste y reserva, sin pérdidas en ningún conjunto ni nuevas exposiciones
   en controles, efectos indebidos, duplicados o salidas a un modelo. La grilla
   solo negativa debe permanecer sin exposiciones nuevas. Sin recibos no se
   puede concluir mejora de ejecución. Ningún informe promueve una versión.
