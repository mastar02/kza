# WE5 · Contexto posterior al nombre en el detector de ritmo

Estado `proposed` del 17 de diciembre de 2026 UTC. Protocolo anterior al
productor y a la medición sobre la base `39da5090`. ¿El sonido que sigue
al posible vocativo impide que el mismo detector alcance su umbral en
una frase de corrido? Se conocen los resultados ordinarios de
[BA15](ADDRESSED_CONTROLS.md). De 16 apagados literales, nueve se
publicaron, cinco quedaron sin cruce ordinario y dos sólo cruzaron en
las vistas de ritmo sin detección. Mantener separados esos tres grupos.
BA15 es exploración, sin ajuste ni afirmación de independencia.

## Una intervención fija

Usar exclusivamente las 1.152 ondas de `ba15-bank-a`, en el orden del
manifiesto SHA-256
`44f21b682cc3f2bfa4d59a0a6354276092737caab9b622905e32c32f369e5dcf`.
Verificar todos los WAV S16LE mono a 16 kHz, sin saturaciones anotadas,
143.349 cuadros completos de 1.280 muestras. Sin relleno. Repetir en
otro proceso invirtiendo las ondas, nunca sus muestras. CPU y los cinco
activos exactos de `tests/voice_lab/dual_phase.rs:108–131` de la base
(biblioteca ORT, Silero, mel, embedding y Nexa). Sin P12 ni verificador.

1. Reiniciar por onda Silero y los tres bancos. La referencia recorre
   la onda original con la primaria y ambas vistas 11/10 y 12/10.
   El control negativo duplica ambas vistas con otras instancias y la
   señal intacta. Exigir el mismo máximo por cuadro bit a bit. Para el
   contraste usar otra copia independiente de las vistas, con la misma
   fase e historia inicial. No alterar los tiempos del original.
2. El ancla `a` es el primer índice desde cero en que coinciden
   VAD ≥ 0,35 y RMS ≥ 0,002 del cuadro original (como en
   [SC2](ADAPT_WINDOW.md)). Comparar en f32. Si falta, si `a < 5`
   o si algún VAD de `[a−5,a)` es ≥ 0,20, abstenerse. No buscar otro
   inicio. La condición describe cinco cuadros con VAD bajo. No prueba
   que el fondo esté vacío ni que el inicio corresponda al nombre.
3. Conservar los diez cuadros desde el ancla (800 ms, horizonte de
   referencia de [WE2](WAKE_ELASTIC.md)). Sólo en la copia, sustituir
   los cinco cuadros de `[a+10,a+15)` por los de `[a−5,a)` en orden,
   hasta el límite de observación de 1,2 s de SC2. Si se acaba el WAV
   antes, medir sólo lo disponible. Verificar la igualdad de la copia
   con el banco antes de intervenir. Al terminar, descartar su estado.
   Fuera de esos instantes, incluida toda abstención, usar el banco
   original. Ninguna muestra modificada llega al VAD o a la primaria.
   No interpolar, cambiar el nivel, mover la fase ni usar el texto.
4. El umbral primario es 0,40 y el de las vistas 0,55, ambos inclusivos
   en f32. Una coincidencia puede deberse a una discontinuidad en la
   sustitución o a otra voz. El efecto sólo identifica dependencia del
   contexto acústico. No identifica un límite fonético.

## Salida y contraste independiente

Un JSONL privado nuevo por dirección, una fila por onda, sin muestras
ni texto. `id` es la clave sintética, `sha256` la huella WAV, `pcm` la
huella del vector completo f32le S16/32768, `frames` su cantidad de
cuadros. `anchor` es `a` y `eligible` indica si se cumplen las condiciones
del punto 2, incluso si la onda acaba antes de intervenir. `trace` contiene
por cuadro seis enteros u32, los bits f32 de primaria, máximo del banco,
VAD, RMS, máximo del control y máximo del contraste en ese orden.

- `first` y `post_first` son los primeros índices en que cruza la primaria
  **o** el máximo respectivo, original o de contraste. `combined_first`
  es el primer cruce entre ambos. Los índices ausentes valen `null`.
- `new` significa sólo contraste con cruce. `lost` significa sólo
  referencia con cruce. `earlier` requiere ambos presentes y contraste
  anterior. Medir la pérdida en la sustitución, aunque la unión la oculte.
- `exposed` identifica un control (`request=false`) con al menos un
  cuadro donde el contraste llega a 0,55 y el banco queda por debajo,
  incluso con otro cruce previo. Es exposición acústica, no una lectura.
  Las etiquetas sólo se aplican después de generar las puntuaciones.

Cotejar ambas direcciones por orden exacto y luego por clave. Exigir
paridad de cada fila y cotejar la referencia completa contra la caché
y los WAV revalidados de BA15 mediante `addressed_inputs.load` y
`rearm_proof_inputs.signal`. Informar abstenciones, primeros cruces,
cruces adicionales por cuadro, adelantos, demoras y pérdidas por voz,
perfil, grupo inicial y categoría. Contar prematuros con extremo
exclusivo del cuadro ≤ inicio anotado y tardíos después de fin + 800 ms.
Separar los apagados de corrido sin interferencia (`near` y `far`) de
`pause` y `overlap`. No sumar réplicas como casos.

Descartar ante cualquier divergencia, nueva exposición o adelanto de
control, nuevo prematuro, pérdida o demora de un pedido. Exigir al
menos un cruce oportuno nuevo en apagado literal de corrido sin cruce
ordinario. No escoger variantes después de ver la medición. Un resultado
favorable sólo justificaría otro ensayo con controles de pago, citas
y voces de medios, por separado de BA15. No se prueba el endpoint, la
verificación de texto, los permisos, la atribución ni la casa. No hay
uso en vivo, cambios de autorización, publicaciones ni acciones.
