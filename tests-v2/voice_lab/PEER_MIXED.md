# HF15 · Cuándo el cambio de nivel impide evaluar la voz del segundo canal

**Protocolo propuesto** · 17 de diciembre de 2026 UTC · base `a7811cff`.

[HF10](SOFT_VOICE.md) mide el canal alternativo en ventanas de 25 cuadros
de piso y otras de 25 cuadros de nivel tenue del activo. Al pasar de una
situación a la otra, las dos rachas pierden el resto. Puede no haber una
sola lectura aunque el activo esté bajo durante varios segundos. Medir
dos alternativas antes de cambiar la selección de una ventana privada.

## Qué se mantiene fijo

Usar las 72 fuentes habladas de [HF6-S](PEER_PHASE.md) en el mismo orden,
con sus marcas y ganancias, y sus 40 controles sin voz. Verificar el
manifiesto de ajuste y las 184 ventanas de HF5, incluidos los 48 testigos
de voz principal. Se conserva el canal alternativo. Las categorías del
activo se simulan en paralelo al mismo audio. No se modela la correlación
entre micrófonos ni se infiere cuál fue el estado de un dispositivo real.

Usar 100 cuadros de 80 ms, después del calentamiento, numerados desde cero.
Para cada combinación de señal y patrón, desplazar el inicio marcado
por todos los cuadros enteros con contacto en esos ocho segundos, como
en HF6-S. Para cada control sin habla usar inicio y longitud cero. Los
patrones sólo definen cuándo se permiten mediciones. `f` es piso digital
y `s` es el nivel tenue de HF9. `x` interrumpe las dos rachas y no puede
ser parte de una medición. Repetir el motivo completo y cortar al final
del cuadro 100. Los números indican longitud en cuadros.

| Patrón | Motivo |
| --- | --- |
| floor | 100f |
| soft | 100s |
| alternate | 1f 1s |
| flutter | 4f 8s |
| halves | 12f 13s |
| short_floor | 1f 24s |
| short_soft | 24f 1s |
| full | 25f 25s |
| before | 24f 25s |
| after | 26f 25s |
| long | 41s 34f |
| interruption | 12f 12s 1x |
| gap | 10f 14s 1f 1x |
| isolated | 1s 49f |

## Tres calendarios causales

- `current` evalúa cada grupo completo y disjunto de 25 cuadros
  consecutivos en la misma banda. Conserva las posiciones de HF6 y HF10.
- `edge` conserva esas mismas ventanas. Al ver el primer cuadro en
  la nueva banda, si los 25 anteriores son válidos, mixtos y todavía
  no se han usado, evalúa esos 25 cuadros. El cuadro del cambio sólo
  sirve de testigo. El resultado no puede estar listo antes del final
  de ese cuadro. No se infiere un cambio al llegar al final de la serie.
  Las ventanas son disjuntas y las solicitudes deben estar separadas al
  menos 24 cuadros. No se toma una cola por concedida.
- `joint` cuenta 25 cuadros consecutivos elegibles sin distinguir piso
  y tenue, y repite desde allí. Un cambio de fase puede dejar fuera una
  ventana que sí tenía el método actual. Medir estas pérdidas por caso.

Usar el mismo Silero en CPU, ONNX Runtime 1.24.3, un hilo y contexto
limpio por señal diferente. Mantener tres picos consecutivos de al
menos 0,50. No contar como contacto los últimos 256 muestras sin
inferencia. Compartir sólo picos de ventanas S16 idénticas y cotejar
el orden de las consultas y los resultados en la repetición. Un fallo,
una medición ausente o una divergencia invalida la comparación.

## Denominadores y decisión

Separar marcas íntegras de solicitudes de encender y apagar, otras
frases íntegras, marcas parciales y controles sin voz. Distinguir
oportunidad, contacto, positivo, coincidencia con la marca y tiempo
mínimo de disponibilidad. Medir cambios emparejados frente a `current`,
incluidos positivos nuevos sin contacto, y contrastar por patrón,
nivel y distancia. Las combinaciones reutilizan las mismas 112 fuentes.
No son observaciones independientes de una casa.

Investigar una alternativa para medir si agrega coincidencias en pedidos
íntegros sin perder ninguna en el conjunto hablado, sin nuevos positivos
en controles ni fuera de la marca y sin romper la disjunción. Exigir
igualdad de las tres en las dos rachas homogéneas. Simular la geometría
no acredita disponibilidad del lector, privacidad, ausencia de secuelas
en captura ni eficacia en personas. Ninguna lectura activa un pedido,
elige un canal ni autoriza una acción. No se modifica la configuración.
