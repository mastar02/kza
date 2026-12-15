# Validación de persistencia entre cuatro salas

## Prerregistro de una única regla

**Estado** `proposed` · 15 de diciembre de 2026. Laboratorio sintético
local, sin reproducción, permisos nuevos ni acciones. Hipótesis cerrada
antes de correr la matriz de atribución en `holdout`. Este banco ya se
usó en otros experimentos de voz. Es independiente del ajuste de esta
regla, pero sus resultados de reconocimiento previos ya se conocen.

### Referencias fijas

- En `a0b544e16bb78843baba31a6d221c244f542758a`, el ensayo
  [de ajuste](ARRAY_PERSISTENCE.md) `rc30wi2.json`, SHA-256
  `e91dad12f28522e963724206f9a8f5f4aaac18ed98d009a3aa73446da2205a88`,
  alcanzó cero salas erróneas claras con retención de 672/672,
  984/986 y 1984/2000. Congelar sus 75 referencias de código y entorno
  (`nbest.fingerprint(source.runners)` igual a
  `106e9d20dadd307d507390e26ed8b9a84808612753b4dc14b0e149e0a126e9d7`).
- Usar exclusivamente el manifiesto sintético de `holdout`, SHA-256
  `ad400c763e6d2f5cc6a01317599c561d5547d952b5348172f25b8420a6cc3140`.
  Validar la cuadrícula y todos los WAV, incluso los no elegidos.
  No leer el banco `blind`. Exigir 15 textos de pedido distintos sin
  solapamiento con `tune` tras minúsculas, descomposición Unicode y
  extracción de palabras sin tildes. Las dos voces tampoco comparten
  pesos con el ajuste. Verificar las cuatro mezclas de cada voz y texto.
- Usar exactamente `rebind_reads.PRIMARY` y `rebind_reads.PROBE` con
  Silero `1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3`
  y ORT CPU `12e097b0705253189cd2cde73a091febefb7348edcfe606cd54aec010a4bab2b`.
  Misma recuperación por pareja e intervalos de 80 ms.

### Diseño y condiciones de rechazo

1. Seleccionar una onda por voz y pedido con nombre para `near`.
   Separar de antemano otras tres matrices de estrés con `far`, `pause`
   y `overlap`, cada una con su onda original. Conservan las dos voces
   y los mismos 15 textos. `overlap` comparte el medio mezclado entre
   canales. No representa un hablante independiente en otra sala.
   El orden por voz y el ruido se derivan de `array_lab.fixed` con
   la identidad original de cada onda de validación.
2. Repetir los ocho perfiles de `array_lab.PROFILES`, las cuatro
   rotaciones y ambas entregas del ajuste en cada caso. Mantener
   `TARGETS` y no usarlo para inferir, intervenir ni elegir ganador.
   Hay 1920 filas por matriz y política. De ellas 1200 tienen origen
   definido. Otras 240 corresponden a empate, 240 a desconexión
   y 240 a silencio. Son repeticiones correlacionadas, en total
   7680 filas por política. No equivalen a 7680 hablantes ni pedidos.
3. El lector de prueba Rust admite un conjunto limitado de nombres de
   archivo. Asignar cada lote de 30 WAV a los nombres temporales
   `tune-2-900-0` hasta `tune-2-929-0`, fuera del inventario de ajuste.
   Usar un directorio nuevo privado, sin enlaces, con copias idénticas
   comprobadas por SHA-256. La biyección y el plan de `holdout` quedan
   en el informe. Cambia únicamente el nombre del archivo que abre
   Rust. No interviene en orden, semilla, etiqueta o evaluación.
4. Ejecutar primero la referencia primaria y después el contraste
   simultáneo `primary`, `desk_p12` y `all_p12` con testigos por cuadro.
   Exigir identidad de mezcla, traza primaria, contadores y publicaciones
   primarias en ambos recorridos. Solo puede diferir el orden de mensajes
   concurrentes. Las políticas P12 son hipotéticas. Exigir los mismos
   recibos para la elección original, el margen y la persistencia.
   Reutilizar literalmente la [regla prerregistrada](ARRAY_PERSISTENCE.md#única-hipótesis)
   y su puntuación. El único cambio permitido es aumentar la ambigüedad.
5. Por cada matriz y política, conservar claridad en al menos el 98 %
   de los aciertos claros originales con origen definido. Exigir un
   denominador positivo, comparar con enteros y exigir cero errores
   claros, publicaciones duplicadas o en silencio y elecciones claras
   en empate o al perder el origen. Medir también pérdidas y cambios
   por sala, perfil, orden y voz. Un cambio de resultado con señal
   idéntica entre `clear` y `early_far` invalida el pase de esa política.
6. Decidir por separado para `near` y para cada estrés. En cada matriz
   deben pasar las tres políticas. Un fallo en cualquiera rechaza el
   conjunto para una prueba posterior sin ajustes. No combinar los
   denominadores de estrés con los de `near` ni elegir retrospectivamente
   la mejor condición. Conservar el resultado negativo. Un pase global
   solo indica que esta prueba sintética no refutó la hipótesis.
   No autoriza despliegue, ni mide precisión de acciones, ASR, latencia
   del servicio o comportamiento de micrófonos reales.
