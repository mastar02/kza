# Presión previa sobre el detector de sala

## Protocolo GP1 registrado antes de la ejecución

Hipótesis. El mismo pedido sintético puede dejar de detectarse o publicarse,
o llegar con otro inicio o final, cuando la sala acaba de acumular rechazos.
Una menor exposición a activaciones sin nombre sería una contrapartida. Medir
los dos efectos sin ajustar la política. No extrapolar la frecuencia de estos
estados en la vivienda, su causa, la tasa de aciertos de ASR ni la ejecución
de órdenes.

Fijar los tres bancos completos de [inferencia](INFERENCE_CACHE.md).
Usar cada WAV una vez por brazo en el orden del manifiesto. La unidad es una
onda, con estado de sala nuevo. Conservar ajuste, controles y primera reserva
por separado. Excluir `blind`, pares y cualquier audio real.

| Banco | Ondas | SHA-256 de la caché que se lee |
| --- | ---: | --- |
| tune | 348 | `bf04c1b58835283fb2e5898f8bc898c0ccdd9272b1a77201f1fec11ed5126246` |
| guard | 576 | `dc7d95751a90c2ec4ee28b3bcbff9c751c9d19cb7e176b9dd4019f89a15d5dde` |
| holdout | 280 | `567af3f06d781237a154c8f6a3d89c8718750ca1711eb3655fa6dffa7cff55ae` |

Usar como control histórico las tres capturas de `rc32base1` del commit
`7810e9b24e9b790b1ad163e628e3e95975b4a3a1`. Repetir A con el mismo
binario que B y C. Para cada WAV inicializar una sola vez el guard de
`RoomPipeline` mediante `record(now, Rejected)` antes del primer cuadro.

| Brazo | Rechazos previos | Estado inicial | Piso de la vía principal |
| --- | ---: | --- | ---: |
| A | 0 | Normal | 0,40 |
| B | 3 | Strict | 0,45 |
| C | 9 | Cooldown | 0,85 |

Los rechazos iniciales no crean cuadros, publicaciones ni estadísticas de
micrófono. El resto sigue el flujo del laboratorio, incluido el verificador
local de captura, las vías secundarias, los relojes reales y las transiciones
naturales del guard. Se reproduce acelerado. La prueba no estima los segundos
necesarios para recuperar la escucha ni simula una orden anterior superpuesta.

## Ejecución

Compilar sólo el test con `hardware,voice-lab` en Linux. Usar el entorno de
[lectura de caché](INFERENCE_CACHE.md) limpio de opciones adicionales,
con modelos y biblioteca originales. Para cada banco, `BANK` es el nombre
del banco, `CACHE` su caché registrada, `LAB` el directorio de los bancos y
`NEW` un directorio privado nuevo fuera de Git. Usar rutas absolutas.

```sh
umask 077
export NEXA_LAB_BANK="$LAB/$BANK"
export NEXA_LAB_MODELS="$LAB/assets/models"
export NEXA_LAB_THRESHOLD=.40
export NEXA_LAB_CACHE_READ="$CACHE"
for count in 0 3 9
do
    NEXA_LAB_GUARD_REJECTIONS="$count" \
    NEXA_LAB_CAPTURE="$NEW/$BANK-g$count.jsonl" \
        cargo test --locked --offline -p nexa-audiod --features hardware,voice-lab \
        --test voice_lab -- --ignored --exact synthetic_capture || exit 1
done
```

El selector acepta exclusivamente las cadenas `0`, `3` y `9` en lectura con
la cabeza de referencia y banco multivelocidad a 0,40. No aplicar P12 aunque
la caché lo contenga. Sin otros experimentos. Cada captura y su
`.cache.json` usan rutas nuevas. Conservar la política original en A.
B y C requieren el campo numérico `policy.guard_rejections` con su valor
exacto. La ausencia de la variable conserva el funcionamiento habitual.

## Comparación pareada

1. Verificar huellas externas de cada captura e informe auxiliar, políticas,
   caché, modelos solicitados, manifiesto, WAV, orden, cobertura completa y
   trazas iguales por cuadro. Excluir tiempos de verificación y del proceso.
   Contrastar el control histórico y A antes de atribuir efectos a B o C.
   Si cambia la captura estable, marcar el contraste como no concluyente y
   separar los casos discordantes. No descartar ondas para mejorar las tasas.
2. Para A frente a B y A frente a C registrar ambos aciertos, pérdidas,
   ganancias y ambos fallos por presencia de detección y de publicación.
   Desglosar pedidos, acciones, nombre, casos sin nombre y sin pedido. Informar
   denominadores, también cuando son cero. Para negativos sin nombre contar
   detecciones y publicaciones por hora sintética usando todas sus muestras.
   Separar ondas con varias publicaciones y tramas bloqueadas. Una trama
   bloqueada no equivale a una orden perdida.
3. Comparar por onda la geometría ordenada de todas las publicaciones
   (inicio, fin y tipo). Cuando hay publicación en ambos brazos, medir cambios
   del primer recorte, inicio posterior al comienzo anotado por más de 100 ms,
   fin antes del final anotado y señal de corte previo. Informar cambios de
   selección, ausencia de voz, descarte e incompletas. Mantener identificadores
   sintéticos para revisar discrepancias sin guardar texto ni audio.
4. No invocar ASR sobre los recortes ni enviar órdenes a Brain o a la casa.
   Estos contrastes describen el costo de cada estado inicial. No habilitan
   cambios en producción ni justifican reducir los umbrales.

## Lectura del ensayo

La implementación de captura del protocolo GP1 está en
`eafd0fb18662fbd9657c6bb5a0b5d68817863443`. El informe de caché no certifica
el binario ejecutado ni los pesos de Parakeet. Registrar el SHA de compilación
junto con cada corrida. El lector registra por separado su propio Git limpio,
las huellas del código y las políticas observadas.

Pasar por cada brazo la ruta absoluta de la captura, su SHA-256 y el del
informe adyacente `.cache.json`, en ese orden. Obtener las huellas de cada
corrida al producirla. El lector no sigue rutas guardadas en archivos de
sumas. Además de los argumentos contrasta las seis huellas originales de
`rc32base1` y las tres de caché fijadas. Las cuatro capturas y sus informes
deben ser archivos diferentes aun si se repiten exactamente los bytes.

```sh
python tests-v2/voice_lab/guard_pressure.py "$LAB/$BANK" "$OUT" \
    --original "$BASE/$BANK.jsonl" "$BASE_SHA" "$BASE_SIDE_SHA" \
    --normal "$NEW/$BANK-g0.jsonl" "$A_SHA" "$A_SIDE_SHA" \
    --strict "$NEW/$BANK-g3.jsonl" "$B_SHA" "$B_SIDE_SHA" \
    --cooldown "$NEW/$BANK-g9.jsonl" "$C_SHA" "$C_SIDE_SHA"
```

El destino `OUT` debe ser nuevo y externo al banco y a Git. Para cada banco
`run.json` agrupa por ondas totales, pedidos, acciones, nombre, ausencia de
nombre y ausencia de pedido. Estas categorías se solapan. Cada grupo tiene
`arms` y `vs_normal`. El último registra las cuatro celdas de cada contraste
pareado. Los desplazamientos de corte sólo incluyen ondas publicadas en ambos
brazos. Un signo positivo indica un corte posterior. Los intervalos de Wilson
son descriptivos porque varias ondas comparten voces o textos sintéticos.
Las tasas horarias usan la duración integral sin nombre. Un denominador vacío
da un valor nulo. `cases.jsonl` conserva identificadores, contadores,
geometría y huellas, sin texto de verificación ni PCM.

| Salida | Significado |
| --- | --- |
| 0 | Comparación completa con control estable |
| 2 | Evidencia inválida o destino inadecuado |
| 3 | Control discordante, comparación descriptiva sin atribución |

Una traza alterada invalida la entrada. Si sólo cambia una decisión estable
del control, revisar `result.control_drift_ids`. El contador `guard` mide
cuadros bloqueados de la vía principal. Un veto en la vía multivelocidad
puede causar una pérdida sin sumar cuadros a ese contador.
