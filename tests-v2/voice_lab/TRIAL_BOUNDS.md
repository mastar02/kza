# AC6 · Bordes de actividad de cada toma privada

**Estado** `proposed`, 16 de diciembre de 2026 UTC sobre `43afca44`.
Durante el ensayo AC5 se observaron cambios en actividad que no siempre
se reflejaban en palabras. Dos recortes pueden sumar los mismos cuadros
de voz, con un inicio o un final muy distinto. Se fija el contrato antes
de medir bordes. Nunca recuperar una orden a partir de estos valores.

## Unidad y evidencia

Cada renderizado de una misma toma conserva `silero80-v1` de AC4. Un
solo recorrido, estado frío al empezar cada variante. Mantener el cursor
de 512 muestras entre los bloques de 1.280 muestras, con dos y tres
ventanas completas alternativamente. El cuadro final parcial no se mide.
Un positivo exige pico Silero de al menos 0,50. Un positivo fuerte exige
además RMS de al menos 0,006 medido sobre el cuadro completo. El resultado
es temporalmente grueso. No ubica una sílaba ni demuestra recorte.

Añadir `TrialVoiceBounds bounds = 6` a `TrialVoice` en el RPC ML.
El bloque tiene cuatro `optional uint32`, todos obligatorios si se emite.
Objeto JSON opcional `trial_voice.bounds` sólo al pedir la nueva capacidad
privada `voice_bounds: true` tras `turn_signals: true` con todo su prefijo.
No propagar esta capacidad a rutas públicas ni de análisis, ni a la
autorización de voz. La respuesta puede carecer de bordes. Nunca fabricar
ceros si falta el bloque, ni descartar el resto por la omisión del motor.
Brain omite el bloque incoherente de ML conservando contadores válidos.
Web y panel rechazan una página mal formada en lugar de sanear o recortar.
No cambiar el transporte de lecturas, el consentimiento o el vencimiento.

- `first` y `last` son los índices del primer y último cuadro positivo.
- `first_strong` y `last_strong` son los del primer y último positivo
  fuerte. Ambos pares empiezan en 1. Un par 0, 0 representa exactamente
  el conjunto vacío, sólo con recuento cero.
- Para un par con conteo n positivo debe cumplirse
  `1 ≤ primero ≤ último ≤ frames`, con ancho inclusivo al menos n.
  Los dos extremos coinciden si y sólo si n es 1.
- Si hay fuertes, sus extremos se incluyen en el intervalo de voz. El
  número de positivos menos el de fuertes es al menos el número de
  extremos exteriores distintos, uno por cada lado que difiera.
  Con S fuertes, ancho inclusivo W y racha máxima L, exigir
  `S ≤ L × (W − S + 1)` y `(L = S) ⇔ (W = S)`. Se conservan los límites,
  las cotas de energía y la validación anterior del recuento. Una serie
  con fuerte en los dos extremos y huecos requiere al menos dos rachas.
- Por convenio el cuadro i abarca desde `(i − 1) × 80` ms inclusive
  hasta `i × 80` ms exclusive del tramo. Los extremos dejan desconocida
  la actividad intermedia. No mostrarlo como habla continua. No sumar
  observaciones de distintos micrófonos, etiquetas de hablante o tomas.

## Contraste y condiciones de descarte

1. Demostrar con secuencias ternarias sintéticas la necesidad y suficiencia
   de las cotas anteriores. Incluir duraciones 1 y 87 y valores de frontera.
   Verificar que las proyecciones privadas antiguas conservan sus campos.
   Los clientes anteriores no reciben los bordes sin negociación.
2. Contrastar las mismas 975 señales de [AC5](ACTIVITY_READS.md) por 2
   niveles y 3 ajustes, inventario y orden congelados, en ambos sentidos.
   Sin volver a ejecutar STT. Exigir igualdad de cada contador previo con
   ambas pasadas selladas. Validar también contra una segunda implementación
   de los tiempos de cuadro. Sin nuevas inferencias en la ruta en vivo.
3. Separar primera y última posición por nivel y ajuste, positivos y
   fuertes, ausencias, bordes de la toma (primer o último cuadro) y
   desplazamientos de al menos dos cuadros. Informar por separado pedidos,
   controles y apagados literales cuando haya comparación por banco.
   Medir la coincidencia entre cambios de comienzo y error de palabras,
   condicionada a ambas lecturas. No convertir una coincidencia en causa.
4. No aumentar la cantidad de lecturas, la memoria reservada por toma o
   la retención, ni publicar marcas de tiempo absolutas, puntuaciones o
   secuencias por cuadro. Nada de audio, etiquetas o transcripciones en los
   resultados de producción. Mantener la pausa y la destrucción al cerrar.
   No promover si falla integridad, vigencia, paridad o aislamiento.
   Medir p50, p95 y p99 de la prueba local. No cambiar el umbral o canal
   como resultado de esta comparación descriptiva.
