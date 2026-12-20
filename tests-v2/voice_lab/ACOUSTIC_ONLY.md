# AC9 · Comparación acústica privada sin abrir las lecturas

**Estado** `proposed` · 17 de diciembre de 2026 UTC, base `2cc0eb6f`.
Fijado antes de implementar. Este diagnóstico ya cuenta con las energías
de dos canales y los ensayos de hasta cuatro perfiles. No lee ni copia
audio, texto, identidad de hablante o respuestas de la casa. No añade
estado a las filas ni modifica su vigencia. No pide mediciones nuevas.
Sólo se usa dentro de KZA con la revisión privada habilitada.

## Qué se mide

1. Comparar el cociente de las potencias de voz y de fondo **de la misma
   toma**, con las clases que asignó el detector activo. No es SNR
   físico. Si faltan metadatos de los canales el resultado es `missing`.
   Si alguna clase tiene cero cuadros, `unclassified`. Si hay cuadros
   de ambas clases pero alguna energía es cero, `zero`. En el resto
   comparar en u128 los productos voz del activo por fondo del otro y
   voz del otro por fondo del activo, sin dividir ni redondear. Publicar
   sólo `live`, `other` o `equal`. Los recuentos de cuadros se cancelan.
   Una toma, un voto. Las sumas de energía entre tomas pueden invertir
   la preferencia de cada una. Probar ese caso y ambos canales activos.
2. Cada perfil se representa con exactamente tres claves. `trial_state`
   distingue `absent`, `pending`, `done` y `unavailable`. El estado
   es el del intento guardado, sin verificar ni descifrar su texto.
   `trial_signal` distingue `none` (sin repetición del detector),
   `detector` (repetición sin niveles), `levels` (niveles sin VAD),
   `quiet` (cero cuadros positivos del VAD), `brief` (algún positivo y
   racha fuerte menor de tres cuadros) y `sustained` (racha de al menos
   tres cuadros fuertes). `trial_margin` distingue `unknown` sin niveles,
   `rail` con extremo digital, `below_two` si se alcanzaría la magnitud
   32.768 duplicando, `below_four` si sólo se alcanzaría al cuadruplicar
   y `four` si no se alcanzaría en ninguno. El entero −32.768 todavía se
   puede representar en S16. Usar los contadores existentes
   de cada perfil, con esa precedencia. No implica que convenga amplificar.
3. El perfil ausente o pendiente exige `none`. En los estados terminales
   puede haber medidas incluso si se rechazó el texto. Corresponde
   `unknown` si y sólo si la señal es `none` o `detector`. Las entradas
   de `trial_coverage` son siempre cuatro y en ese orden fijo, neutral,
   otro neutral, pico y pasaaltos de 100 Hz. El otro sólo se permite en
   `command` con contraste distinto de `missing`. `pair_available` vale
   verdadero sólo si la proyección de la serie podría mostrar las
   ventanas del par, con dos mediciones válidas y duración adecuada.
   No deducir una causa de una ausencia ni contarla como silencio.

## Efecto del redondeo en el contraste

AC10 se aplica antes de desplegar esta vista. Conserva la clasificación
original y le agrega una comprobación independiente en cada recorte.
Para una clase de `n` muestras y suma de cuadrados `E`, el intervalo de
RMS previo a un redondeo ideal a S16 va de `max(0, √(E/n) − 0,5)` a
`√(E/n) + 0,5` en unidades del último bit. Es una cota por desigualdad
triangular. Se expande hacia afuera con 32 bits fraccionarios. Se cruzan
los extremos opuestos de voz y fondo de ambos canales, sin dividir por
energía tenue. La desigualdad debe ser estricta.

- `missing`, `unclassified` y `zero` se repiten sin intentar el contraste.
- Con ambas clases y energía positiva, una muestra de magnitud al menos
  32.441 en cualquier parte del recorte da `clipped`. Advierte cercanía
  al límite. No demuestra recorte analógico ni digital.
- Sólo se devuelve `live` u `other` si el signo se conserva en todo el
  intervalo. En caso contrario, incluso en empate, se usa `indeterminate`.
  El cálculo es conservador porque desconoce cada muestra individual.

La máscara de voz sigue siendo la del canal activo. Esta medida no
compensa ese sesgo ni identifica el procesamiento interno del XVF3800.
No selecciona un micrófono y nunca autoriza una orden.

## Transporte

Añadir la capacidad explícita `acoustic_only: true` al final de la secuencia
privada completa, después de `signal_bands`. Es una vista alternativa
de `private_review`, con la misma sala, revisión, actor, permisos, canal
en vivo, caducidad, purga, paginación y comprobaciones antes y después.
Una consulta incompleta, antigua, posicional, pública o por URL no puede
activar esta proyección. No hay alarma, reproducción ni permiso nuevo.
Omitir la capacidad mantiene el contrato anterior byte a byte.

Brain entrega un objeto sólo con `rows`. Cada fila es un objeto con
exactamente estas claves. `room_id`, `index`, `older`, `at_ms`, `expires_at`,
`kind` usan las mismas reglas que la página privada. `channel_contrast`
es el código del punto 1, `rounding_contrast` el resultado de AC10,
`trial_coverage` la lista del punto 3 y
`pair_available` el booleano. Ningún objeto admite representación
posicional, claves extra o valores nulos. No hay vista previa de texto.
Web valida el esquema cerrado, la consulta y los límites de la página
antes de proyectar. Elimina `at_ms` y `room_id` al devolver las filas.
Una medición del par exige `command` y niveles en los dos primeros
perfiles. Con serie, los tres perfiles propios existen juntos. Sólo
`incomplete` puede tener ensayos sin información de canales. No publicar
estas claves en respuestas ordinarias ni en otras páginas. No se agrega
la capacidad a la interfaz habitual.

## Aceptación

Contrastar en Linux con casos sintéticos. Probar inversión del canal,
límites, cero, ausencia de clases, fallo de lectura con niveles, contraste
exacto, contención o ausencia de par, perfiles pendientes, operación
sin abrir sellos, expiración, pausa, rotación y capacidad completa.
Rechazar datos malformados incluso en las últimas filas. No alterar el
archivo al consultar excepto la purga ordinaria. El cliente técnico sólo
puede emitir sumas por sala y tipo de captura en la ventana vigente.
No emitir índices, horarios individuales ni consultas, no escribir
archivos y no mezclar páginas si cambia la autorización o el inventario.
Separar los fallos de medición de lo que ocurre en la ruta de voz.

## Cobertura de las relecturas por canal y origen

La vista opcional PX3 añade `command_origin: true` después de
`acoustic_only`. Agrupa los pedidos por origen de captura
(`direct`, `ambiguous`, `cut`, `secondary`). Las demás filas conservan
su tipo y deben marcar `not_command`. RW160 permite añadir
`read_coverage: true` sólo a esa secuencia completa. Cada fila lleva
un objeto cerrado `read_coverage` con los campos `second` y `third`.
Los únicos estados válidos son `pending`, `done` y `unavailable`.
El segundo significa que se guardó un resultado. Abrirlo podría fallar
y su contenido podría ser incorrecto. El tercero agrupa motivos distintos,
incluidos la falta de voz y un fallo operativo. La proyección consulta
los estados sin abrir las lecturas y mantiene todas las validaciones
acústicas. Una incompatibilidad invalida la página.

En el cliente local autorizado usar
`collect(api, ws, command_origin=True, read_coverage=True)` de
[`acoustic_counts.py`](../../deploy/nexa/acoustic_counts.py). Se exigen
dos recorridos coincidentes de la misma revisión. Si falta una capacidad
se descarta el resultado completo. No volver a consultar con menos campos.
Conservar únicamente los totales. Un contador omitido en un grupo
observado vale cero. Un grupo ausente carece de denominador.

- Las nueve combinaciones `reads_<second>_<third>` se refieren a todas
  las filas del grupo. `without_reads` requiere dos `unavailable`.
- En esas filas se cuentan aparte los pares físicos y los cuatro ensayos
  (canal propio, otro canal, pico y filtro de 100 Hz). Un ensayo guardado
  en el otro canal puede carecer de par o de una medición de voz sostenida.
- RW161 separa primero filas con algún ensayo pendiente y luego las que
  tienen algún perfil ausente. Sólo las demás se reparten entre ningún
  ensayo guardado, uno solo identificado por perfil y varios. Mezclar
  perfiles ausentes con fallos atribuiría ventajas sin comparar canales.

En cuatro pedidos simulados de RW159, dos filas tienen ambas relecturas
indisponibles y dos tienen ensayo guardado en el otro canal. Con idénticos
totales por columna, el cruce puede dar 2/2 o 0/2. Esto mide cobertura
del diagnóstico. Nunca se usa para elegir una orden ni para conceder
permiso de actuación.
