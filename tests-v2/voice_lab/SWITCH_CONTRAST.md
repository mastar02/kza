# WK356 · Prueba de las conmutaciones de WK352 en BA15

Propuesta de laboratorio del 22 de diciembre de 2026 UTC. Congelar la vía
que combina WLA1 con Cohere por igualdad de palabras en
[WK352](LOST_SWITCH.md). En WK352 cubrió siete referencias y tres variantes
del simulador sin propuestas en 60 controles con segundo lector.
Catorce cierres cancelados carecían de esa segunda observación.
Aquí se busca refutar la transferencia a otro banco, con voces rivales,
menciones y controles de sentido. Los resultados de [WN13](LITERAL_DELIVERY_SCORE.md)
para otros decodificadores y fórmulas son conocidos. No es reserva ciega.

## Señal y versiones

- Las 1.152 ondas sintéticas BA15 y las tres vías históricas de GR5,
  current, observe y veto. Conservar las 64 conmutaciones literales,
  las otras 64 conmutaciones, los 64 pedidos restantes y los 960
  controles. No reinterpretar los objetivos de WN9. No elegir vía por
  muestra. Contabilizar las entradas sin publicación en cada una.
- Reconstruir dos veces los mismos **521** intervalos completos mono
  de 16 kHz en formato float32, 22.158 cuadros. Preservar la identidad
  de las dos copias BA15 y del calendario GR5. Una lectura por intervalo
  distinto y sentido. No alterar relleno, ganancia ni selección.
- Verificar WN13-I en su entorno, la adquisición en GR5 y el calendario
  de primeras publicaciones en la mezcla de versiones registrada.
  Sólo se autoriza audio sintético. Cualquier diferencia de bytes,
  reloj de muestras, posición, entorno o banco impide combinar resultados.

| Entrada | SHA-256 |
| --- | --- |
| Catálogo GR5 | `9eddf90504f562f790904820b0d8c4725bbe046922337fe4f4082a9f0fc253cb` |
| Índice WN13-I | `04674dbe628ad72a15fe27eaa39531c12c3d8c044247c250f218f4213718899d` |
| Filas PCM | `d18f13a701bf0d98c3303a5c4f82c29a7bc335ec10ed45ef3e0220d666e87889` |
| Resultado WN13 | `f3a0bf7cf5299269e76120531f97af406243dc4c4c683bd6c22fd7a5f9301b47` |
| Regla de WK352 | `469e3daffc04a57ca472d795dd4d6a9322f6f54962dbeaf336278d86d5a13587` |
| Resultado WK352 | `802a2711c26b4b599346bb8ead52974509d70b5dca5e9d8cfcfcba662297720f` |

## Lectores y orden

1. Repetir en CPU la inferencia de WK314 con los pesos de WT102,
   cuatro hilos y cómputo int8_float32 sin pistas de texto.
   Adquirir WLA1, base, WLA2, luego WLA2, base y WLA1 invirtiendo
   el orden de señales al volver. Mantener constantes los parámetros.
2. En CPU adquirir Cohere y después Nano con la misma configuración
   de VD54-I, dos recorridos por lector en orden directo e inverso.
   Guardar el diagnóstico de Sherpa y controlar la terminación.
   Nano comparte familia con Cohere. No se cuentan como dos votos.
   No usar una lectura ausente ni truncada como evidencia negativa.
3. Verificar por separado huellas, repetición y perímetro de cada lector.
   Informar discrepancias, coste por lector, latencia p50, p95, p99,
   CPU, tiempo de carga y memoria. Los primeros textos históricos de
   Turbo en BA15 se conservarán como comparación. No volver a inferirlos
   ni equipararlos a las repeticiones de base. Reutilizar intervalos sólo
   por coincidencia de onda y muestras comprobada en GR5.

## Comparación y descarte

Aplicar sin cambios las reglas de [WK352](lost_switch_words.py).
Conservar por separado cada lector CT2 solo, o exigiendo acuerdo de
significado o palabras con cada lector Sherpa. La comparación primaria
es **WLA1 y Cohere por palabras contra Turbo histórico en current**.
Calcular la propuesta antes de mirar la geometría y la referencia.
Registrar por vía, clase de control, tipo de pedido y lector los cruces,
las publicaciones, la presencia de nombre inicial y la exactitud,
los aciertos de objeto y dirección, los errores e intervalos sin
cobertura. Informar las diferencias entre sentidos y las pérdidas o
ganancias individuales respecto de Turbo. Contar una onda por vía
sin sumar repeticiones ni seleccionar el mejor orden.

El objetivo principal es la conmutación literal correcta con audio
completo, sin indicación de comienzo recortado y con decisión estable.
Vetar propuestas ante un control o fuera de las cuatro fórmulas
literales, objeto o dirección equivocados, pérdida de una negación,
corte de voz, desacuerdo entre sentidos, diagnóstico irregular del
lector, pérdida de un acierto de Turbo o falta de ganancia neta en
apagados de luz. Las demás vías son diagnósticas. No se infieren
admisiones, acciones, latencias integrales, seguridad, permisos ni
validez de uso en una vivienda. No publicar un modelo con estos datos.
