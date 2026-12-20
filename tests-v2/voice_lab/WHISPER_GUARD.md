# WLA7 · Contrastar el primer tramo antes de confiar en una lectura

## Protocolo del 20 de diciembre de 2026 UTC

En WLA6 una adaptación de Turbo transcribió más pedidos sintéticos y
también propuso cambios y convirtió otros nombres en Nexa. En FT75 se
observó que exigir varias lecturas recorta tanto el riesgo como la
cobertura. Este experimento mide los dos efectos juntos. Los resultados
anteriores son conocidos. Se trata de dos bancos exploratorios y no
demuestran generalización a la casa.

## Población y contraste fijados antes de calcular las tablas

Usar las 1.204 filas de BA1 y las 240 programadas de VD54. Mantener
las cuatro síntesis fallidas de VD54 y todas las ausencias de lectura.
No sumar bancos ni repeticiones. Separar controles, pedidos, partición
reservada, material sin coincidencia conocida con el entrenamiento,
ausencias de la entrega nativa, negaciones, otros nombres y apagado local
literal. Las marcas de inicio y fin y las etiquetas de referencia sólo
sirven para puntuar. El comprobador del texto nunca las recibe.

Tomar exclusivamente el primer intervalo de la vista de pausa por señal.
Exigir igualdad de clave de PCM, extremos y cierre entre WLA6 y FT75 o
FT77. Usar en cada sentido la salida de ese sentido, sin elegir candidatos
por los aciertos. No consultar el segundo tramo ni corregir la frase.
Los tres Turbo de WLA6, Turbo del servicio, Nano y Q17 no se consideran
seis observaciones independientes. Se interpreta incluso una cadena
vacía terminada. Los truncamientos no votan y vetan los tres brazos con
comprobaciones adicionales.

Comparar WLA1 solo con las cinco parejas tipadas y tres condiciones de
veto de `whisper_guard_votes`. El acuerdo sólo se da con nombre y
lectura específica aceptada. `guard_one` y `guard_both` exigen seis
interpretaciones compatibles y uno o ambos corroborantes entre Nano y
Q17. `guard_abstain` tolera además un blanco o relleno sin contradicción.
No eliminar palabras de una lectura para hacerla coincidir con otra.
Conservar las obligaciones de veto del intérprete.

Mostrar el efecto acumulado y la diferencia pareada respecto de WLA1
a igual condición acústica. Mostrar además los descartes de cada
condición acústica respecto al tramo disponible con el mismo lector.
Usar el tramo sin filtro como control descriptivo. Contrastar los cierres
con prefijo suficiente, el detector fonético y el acuerdo de dos umbrales
de FT75, con espera inmediata, original y combinada. No suponer pulsos
de activación de VD54. Comparación principal con ambos umbrales y espera
original, frente a la pareja WLA1 y Nano y a WLA1 solo.

## Interpretación

* Exigir acuerdo tipado de ida y vuelta y cobertura completa del cuerpo.
  Medir por separado la coincidencia de intención y valores sin atribuir
  una sala y la coincidencia calificada de BA1, que exige también el
  destino. En VD54 no hay sala de origen y se deja el segundo dato
  indefinido. Un intervalo sin cierre puede describir una lectura pero
  no da crédito de orden completa.
* Contabilizar toda propuesta de cambio y toda respuesta específica en
  controles si aparece en al menos una pasada, aun con cobertura parcial,
  veto pendiente o desacuerdo en la otra. Publicar pérdidas además de
  ganancias. Si apareció un cambio en un control o una cobertura parcial
  no promover este procedimiento a la ejecución doméstica.
* Ninguna tabla asigna permisos ni mide una acción, un hablante, la
  latencia acumulada o un falso positivo por hora. La fase se limita
  a inventarios sintéticos sellados. No incorpora muestras domésticas.
  No ajustar umbrales, adaptar modelos ni conceder nuevos derechos a
  partir del resultado. El informe sólo conserva agregados y huellas.

## Repetición sin inferencia de audio

Desde el árbol de la corrida con los inventarios locales completos y
el binario de pruebas de `transfer_router` compilado como desarrollador,
en el entorno local de WLA6 y sin red para los modelos, usar una ruta
absoluta privada fuera del repositorio. Conservar las matrices de WLA6
hasta completar la verificación. La comparación verifica las dos pasadas
de cada lector y vuelve a interpretar sólo las primeras ventanas. No se
anota ninguna frase en los nuevos archivos.

```sh
export PYTHONPATH="$PWD/tests-v2/voice_lab:$PWD/workers/nexa-ml/src:$PYTHONPATH"
pin=$(python -BsP -m whisper_guard_run "$LAB" "$BIN" "$SHA256")
python -BsP -m whisper_guard_run "$LAB" "$BIN" "$SHA256" --verify "$pin"
```

`wla7-guard1` debe estar ausente la primera vez. Cada ejecución verifica
las entradas antes y después de las proyecciones. La segunda exige el
mismo índice y el mismo informe en bytes. Los pares de cifras son
ganancias y pérdidas por posición, en ese orden. Las propuestas brutas
de WLA1 incluyen lecturas sin interpretación específica. Se mantienen
separadas de las interpretaciones que llegan a votar.
