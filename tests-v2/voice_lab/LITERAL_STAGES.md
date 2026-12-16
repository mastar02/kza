# BA10-L · Pérdidas del apagado literal en KS2 y LQ1

## Prerregistro del 16 de diciembre de 2026

Estado `proposed`. Diagnóstico retrospectivo de dos experimentos sintéticos.
Se conoce el resultado agregado de BA9-R. Falta localizar las pérdidas de
la primera publicación. LL1 estudió otro corpus y SV2-B comparó verificadores.
Aquí se conserva Parakeet y se compara cada WAV consigo mismo en cur y H90.
No elegir el mejor recorte ni variar el decisor, los modelos o los umbrales.
No se autoriza promoción, inferencia nueva ni contacto con la casa.

### Población y evidencia

- Una sola condición, `on_off.silent` de BA9-R. Luz encendida, Cosmos
  apagado y ninguna propuesta forzada. Conservar llamadas al modelo simulado
  como observaciones. Reabrir ambos juegos de evidencias originales mediante
  los validadores BA9-R de `08e87d8d`, incluidas cachés, ondas, intervalos,
  lecturas, firmas, orden y todos los recibos de las dos grillas. Exigir que
  los totales de los grupos y brazos concuerden con el informe ya sellado
  `ba9r-rc46ba9r1.json`, SHA-256
  `4d79d8c7797e0171d9ee4a45339af535e717f487ab1d01228b89844ca2659b22`.
  No usar la proyección de BA7 ni ensayar condiciones adicionales.
- KS2 par 0 de SPEAKER_RESERVE, tres voces y tres perfiles. Nueve
  pedidos literales y nueve controles con negación. LQ1 par 6 de
  MODAL_RESERVE, cuatro voces y tres perfiles. Doce pedidos literales y
  doce controles de conversación. Cada cruce de voz sintética y perfil
  debe contener exactamente un pedido y un control. Conservar todas las
  ausencias. Sin extrapolar a otras frases o situaciones domésticas.
- Comparar dentro de cada reserva y grupo, por voz sintética y por perfil.
  Medir transiciones pareadas de etapa entre detectores y pérdidas en común.
  En LQ1 comparar también `near` con `pause` a voz fija en cada detector.
  El segundo añade exactamente 9.600 muestras entre nombre y cuerpo.
  Verificar posición, duración de ambas partes y semilla. En KS2 se produjo
  la frase entera, sin límites de palabras conocidos ni pausa inyectada.
  Las voces de una reserva no corresponden a las de la otra.

### Particiones fijadas antes de abrir los originales

1. Por onda y método, conservar como acierto sólo `first_full_hit` de TR1.
   Con esta condición todo acierto debe ser una transición. Distinguir
   falta de detección, detección sin selección y selección sin publicación.
   Contar por separado los cruces f32 del detector primario y del banco
   secundario, incrementos estrictos de H90 y contadores del emisor. Un cruce
   no identifica qué disparó una publicación ni la razón de una ausencia.
2. En el pedido publicado sin acierto identificar primero ventana parcial
   o ausente sobre el intervalo de voz anotado. Separar inicio tardío y fin
   anticipado. En LQ1 medir además la cobertura individual del nombre y del
   cuerpo. La marca de voz previa, la disputa y la evidencia de cola son
   observaciones aparte. Ninguna demuestra por sí sola un verbo cortado.
3. En ventana íntegra, registrar un intento posterior que invalida el primer
   acierto si procede. Si hubo POST comprobar destino, operación y argumentos,
   confirmación estricta y estado observado del doble, en ese orden. Distinguir
   un plan confirmado sin crédito TR1. Conservar historial o cambio sin POST.
   Sin envío separar los motivos explícitos de cola, invocación, seguridad,
   sala y verificación secundaria, lectura no consumida, admisión sin envío y
   rechazo restante. No deducir destino del texto ni veto del silencio.
4. Para controles usar el mayor contacto observado en cualquier entrega.
   Distinguir intento o cambio, admisión, llamada, respuesta o reproducción,
   publicación sin contacto y los tres tipos de ausencia. En ambos grupos
   conservar todos los contactos y riesgos TR1 aunque sólo se analice en
   detalle el ordinal cero.
5. Cruzar la etapa anterior con un indicio léxico distinto, primera lectura
   Turbo consumida del ordinal cero frente al pedido literal. Distinguir
   falta de publicación o uso, vacío, nombre inicial, negación, varios
   verbos, sentido contrario, falta del verbo literal, falta del objeto
   `luz`, otra diferencia o coincidencia. Normalización de `word_context_score`
   y sus listas cerradas. Sobre controles indicar también pérdida de
   negación y coincidencia con el pedido positivo. Un verbo de apagado
   distinto no cuenta como verbo literal. Los indicios léxicos no son causas
   de rechazo. Conservar por separado la relectura Turbo sobre el mismo
   recorte y la sombra de Parakeet, distinguiendo uso de mera disponibilidad,
   desacuerdos y `multi_rate_gate`. No suponer verificación por tener texto.
6. Devolver sólo categorías cerradas, grupos y recuentos. Ningún texto,
   ID de onda ni PCM. Exigir cierres de denominadores y pares, huella
   de salida y reproducción completa en `--verify`. Cualquier discrepancia
   de evidencia impide publicar resultados.

## Reproducción y lectura

Desde el checkout limpio, con el informe original y sus insumos sintéticos
en la raíz absoluta `L` del laboratorio, fuera de Git. Cada modo reconstruye
las 48 columnas de recibos y verifica la población literal frente al sello
BA9-R. La salida debe ser nueva. Conservar la huella de la primera pasada y
repetir en la misma revisión.

```bash
cmd=(python -B tests-v2/voice_lab/literal_stages.py "$L" "$L/ba10l-rc46ba10l1.json")
pin=$("${cmd[@]}") && "${cmd[@]}" --verify "$pin"
```

- `combined.requests` suma las 21 observaciones y `combined.controls` sus
  21 controles. En `banks.ks2` y `banks.lq1`, los mismos grupos contienen
  además `by_voice` por índice sintético y `by_profile`. Los índices de voz
  se reinician por reserva. Un mismo caso participa en varias vistas.
- En cada brazo, `stages` asigna una categoría a cada onda y `primary`
  clasifica la primera lectura consumida. En `by_stage` la fila corresponde
  al resultado comprobable y la columna al indicio léxico. Una coincidencia
  `exact` se refiere siempre a las palabras del pedido positivo, incluso en
  controles. Ignora acentos y puntuación. En `first` se separan las lecturas
  disponibles sin uso (`unused`), las consumidas (`used`), el texto secundario
  (`shadow`, `absent` si está en blanco), el veredicto `gate` y el estado
  de la cola con su marca de consulta. `reason.other` agrupa motivos fuera
  de la lista de LL1. Una razón ausente se conserva como `absent`.
- `indicators` y `waves` cuentan ondas con cada indicio y pueden solaparse.
  `capture_totals` suma los contadores de captura del brazo en la reserva,
  `totals` los contactos en todas las publicaciones. Los contadores son
  dispersos. Dentro del denominador aplicable, las categorías omitidas
  tienen cero observaciones. Los WAV sin publicación no aportan lecturas.
- En `h90_vs_cur` las filas representan cur y las columnas H90. En
  `banks.lq1.requests.pause_vs_near` las filas representan la frase sin
  pausa añadida y las columnas la variante de 600 ms de la misma voz.
  `first_full_hit.neither` cuenta pedidos sin acierto en ninguno de los dos.
  En controles observar `published`, `attempted`, `effect` y `changed`.
  Ningún contraste identifica por qué una voz o pausa resultó más difícil.
