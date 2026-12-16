# AC7 · Del ajuste de amplitud a la casa simulada

**Estado** `proposed`. Prerregistro del 16 de diciembre de 2026 UTC.
Se conocen los recuentos léxicos de [AC5](ACTIVITY_READS.md), incluidos
los de controles. No se han vuelto a ejecutar los tres perfiles sobre
el recorrido de la casa. Esto es comparación emparejada de desarrollo,
sin reserva de generalización y sin datos de producción.

## Hipótesis y límites

En AC5 el pico recuperó más textos exactos de los que perdió. La condición
de tres positivos no cambió la selección. Falta comprobar si cambió el
resultado de la casa. Cambiar exclusivamente el PCM de la primera lectura
de Turbo, después de la detección, dejando intacta la grabación original
del doble, los índices del recorte, la segunda lectura con ceros, la sombra
y sus ausencias, la evidencia de canal, las reglas y los permisos. Es una
intervención sobre el transcriptor. No atribuir diferencias al detector,
al firmware o a un cambio de ganancia anterior a la captura.

Control `neutral` con ambas lecturas históricas. Contrastes fijos `peak` y
`hp100` al nivel `native` de AC5. No elegir un perfil por texto ni etiqueta.
Exigir coincidencia de la primera lectura y sus números (salvo tiempos)
con el control histórico para las 975 tomas y coincidencia textual de las
tres con AC5 sellado, también en sentido inverso. Repetir sólo la primera
inferencia de cada perfil con Turbo FP16 GPU 0 sin contexto, celda `000`.
Guardar texto y calidad únicamente sintéticos en el laboratorio local.
Límites de GPU iguales a los de AC5, con exclusión mutua. Informar costes
p50, p95, p99, máximos de memoria y temperatura y discordancias.

- AC5 `0cc619599076b4803f55667f553b28762c6036a5`, sello
  `8b9284f956876e6a9c0f56022f3bc868c2351ea7721d8e95110ce252b4dccb50`.
  Publicaciones `cur` y `h90`. En KS2 79 y 141, en LQ1 113 y 186,
  en MA1 337 y 510. Conservar las 1.144 ondas, también las no entregadas.
- Brain para simulación `be63d61d21899dd0cd4fea84625d289a9c56b1d3`.
  Por banco y perfil, dos brazos por cuatro combinaciones de luz y
  Cosmos por tres dobles del modelo (`silent`, `turn_on`, `turn_off`).
  Cada combinación arranca de su propio estado. Único punto de entrada
  `synthetic_voice_transitions` con cuatro tareas, dobles de servicios y
  entradas `nexa-synthetic-v1` verificadas. Nada se conecta a Home Assistant.
- Verificar los recibos de cada envío, no contar aceptación por el modelo
  como cambio confirmado. Separar primer acierto íntegro, consulta,
  cobertura, duplicados y cambios no solicitados. Comparar por identificador
  para identificar pérdidas ocultas por una ganancia neta. Conservar el
  desglose de apagados literales y controles, incluidos los que no llegaron.
  Escenario de lectura principal `on_off`, modelo `silent`, brazo `cur`.
  No agregar estados, modelos ni brazos como repeticiones independientes.
- Comprobar una pasada inversa de las condiciones y exigir igualdad
  semántica de recibos. Ninguna pérdida de primer acierto, exposición
  de control nueva, cambio accidental, duplicación ni discrepancia de
  inventario es aceptable para proponer un reemplazo. Sin mejora en los
  apagados literales de la vía principal, descartar como solución de
  ese problema. Una ganancia en posiciones ya estudiadas no basta para
  cambiar el producto. Conservar la configuración de voz durante el ensayo.
