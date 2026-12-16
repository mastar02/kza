# BA8-C · Cortesía y publicaciones en pares continuos

Protocolo del 16 de diciembre de 2026, previo a programar y medir BA8.
Se pregunta si la misma criba [BA7-P](BRIDGE_COURTESY.md) preserva
publicaciones íntegras en los [pares continuos](FLOW_PAIRS.md) cuando un
recorte puede tocar otra posición. El banco reutiliza ajuste y controles.
Los márgenes repiten las mismas fuentes. No constituye una validación
independiente ni abre la reserva ciega.

## Evidencia permitida

Usar únicamente estos seis archivos sintéticos del laboratorio externo.

| Archivo bajo `$L` | SHA-256 |
| --- | --- |
| `rc27pairs1/manifest.jsonl` | `5930dbdbfdc5f50a59f46c4714118ee02ec8456f81a00785e71203ab90fa0dfb` |
| `rc27pairs1/zones.jsonl` | `c1293dcf5475c0d15cd4d586874ca9485a8a7d3fae0ae2b96c3fed1000b23d53` |
| `rc27flow1/cur.jsonl` | `b28dc532bb95172618a0bd1a7aabcbc93ee8c52ebc0bc0a2ae0b7fef03293963` |
| `rc27flow1/sub.jsonl` | `1d43dc1018d09755f0d235f204b87c41bb27c93375dabcee3d2174fd1c58ad46` |
| `rc27flow1/cur.jsonl.cache.json` | `81efdcab8d7fadadb66da2d0b722e56ebb730c734f638ddd16c70e4cc9334ced` |
| `rc27flow1/sub.jsonl.cache.json` | `c88e5da46dd62b0a8fd8c1304312c881a25636c5d0e44dd1147ef96de8c08881` |

Separar la adquisición atribuida a `e56e44830c5c9fa2b0d69f2ca782732cedfdd3db`
de la revisión del análisis. Verificar los tres adaptadores de inferencia
de aquella revisión, ambas políticas, huella común de la caché y trazas
primarias iguales cuadro a cuadro con el tiempo de inferencia registrado.
El reloj de entrega era acelerado. Se validan coordenadas, orden y firmas
selladas sin volver a abrir WAV, caché, modelos ni recibos. No se repite
la prueba de unicidad del PCM. Rechazar todo el informe ante evidencia
incoherente, incompleta o modificada.

## Regla congelada

1. Antes de consultar zonas, buscar por onda todas las entregas habituales
   `cur` como subsecuencia de `sub` en orden y con multiplicidad. Usar
   `bridge_proof.signature` para incluir todos los campos excepto `shadow_ms`.
   Comparar la incrustación más temprana con la más tardía. Si falta una
   entrega, cambia el orden, hay ambigüedad de ordinal o algún sobrante no
   es secundario de tipo 5, la onda queda sin proyección y bloquea el
   contraste. Informar su ID y contabilizar ambas observaciones reales.
   No fabricar una publicación ordinaria ni atribuirle un aporte.
2. Copiar cada entrega ordinaria intacta. Para cada ordinal adicional
   conservar sólo si `bridge_courtesy.literal(shadow)` da categoría. Fijar
   BA7 de `8451e848` por la huella de su implementación
   `4e46a7267694da9784a252c2e41178a9541019762a8cb8e9d0de4e3c9f4ba359`
   y las de BA4 y BA5. Sin umbrales nuevos, reglas por ID, etiquetas,
   oráculo de posición, resultado de cola ni selección del mejor recorte.
   Una repetición de dos aportes se analiza dos veces.
3. Abrir las zonas verificadas y puntuar las tres series con
   `flow_pairs_score`. Un intervalo [inicio, fin) es íntegro si cubre una
   única zona completa y es su único contacto. Una sola muestra de la otra
   zona implica mezcla. Separar parciales, fuera de ambas zonas, ausencia
   y contacto múltiple incluso parcial. Fuera de las zonas sólo demuestra
   relleno según las etiquetas. No afirma silencio digital o acústico.
   Conservar aparte inicio cortado, cola continuada o desconocida, selección
   disputada y secundario sin lectura. La marca de cola es tardía, al
   finalizar la onda. Los contadores de selección o descarte son por onda.
   Nunca asignarlos a una posición ni extrapolarlos al brazo proyectado.
4. Separar contactos de controles ya existentes, todo contacto de un
   aporte observado antes de la criba y los de aportes retenidos y
   descartados. El contacto previo sigue contado aunque después se
   descarte. Se desconocen verificaciones que jamás publicaron un recorte.
   Mantener las firmas, posiciones y ordinales sintéticos sin textos.

## Desglose y vetos

Cubrir 72 pares en cada margen de 4, 8, 24, 40 y 96 cuadros, con un
total de 360 ondas, 480 posiciones de pedido y 240 posiciones de control.
Separar primera y segunda posición por margen y orden de los controles
(ambos pedidos, control al comienzo, control al final), incluidos los
contrastes por margen dentro de cada orden. Distinguir el apagado literal
«Nexa, apagá la luz» mediante la fuente `tune-*-001-*` ya sellada. Son
seis fuentes y 30 posiciones. Conservar denominadores incluso sin entregas.

Contar posiciones íntegras, íntegras sin alertas y ambos pedidos íntegros.
Para `sub` frente a `cur` y la proyección frente a cada uno informar
retenciones, pérdidas, ganancias, controles expuestos y duplicación por
posición. Mostrar la cobertura exacta de ondas emparejadas por contraste.
Los contadores de pérdidas y ganancias nunca se compensan.

Cualquier contacto de control, mezcla, duplicación, pérdida de posición
íntegra, alteración de entregas habituales o proyección incompleta bloquea
el resultado, incluso si la criba oculta una exposición de `sub`. Señalar
además cada aporte retenido parcial, fuera de las zonas, con alerta o con
categoría distinta de la referencia del pedido. Mantener el veto de esos
riesgos. Ni el recorte ni la categoría acreditan admisión, acción o acierto.
Este análisis no estima efectos, tiempo de servicio, seguimiento, arbitraje
real ni el comportamiento que tendría una criba en vivo. Nada se promueve.

## Reproducción

En la misma revisión limpia del análisis, cada ejecución comprueba dos
veces entradas, resultado y procedencia. Crear un informe canónico nuevo
`$L/ba8c-rc43ba8c1.json`. El código cero sólo indica cálculo completo.
La evidencia inválida se rechaza sin publicar resultados parciales.

```sh
PIN=$(python -B tests-v2/voice_lab/bridge_continuous.py "$L" ba8c-rc43ba8c1) &&
python -B tests-v2/voice_lab/bridge_continuous.py "$L" ba8c-rc43ba8c1 --verify "$PIN"
```
