# EA3 · Reserva de pausas y cierre anticipado

## Protocolo propuesto el 16 de diciembre de 2026 UTC

Congelar la propuesta de cierre y sus parámetros antes de abrir esta
reserva. Las frases son nuevas respecto de los enunciados completos de
tune, holdout, guard y EA2 al normalizar con `measure.words`. Las voces
ya se han usado en el laboratorio. Cambiar al segundo hablante de Sharvard
no certifica independencia de modelo. No abrir la reserva blind ni usar
estas señales para ajustar umbrales, gramática, vocabulario o permisos.

### Pares

Origen escritorio. Las dos primeras partes de cada fila componen un pedido.
Para formar su control sustituir sólo la parte indicada. Los controles
esperan `none`. El otro fragmento se conserva muestra por muestra antes de
la mezcla. Un control ambiguo admite una aclaración segura. Un rechazo tardío
se puntúa sobre el mensaje entero y se distingue si ya se había cerrado
el recorte. Una activación acústica sin autorización no demuestra ejecución.

| Par | Pedido | Primera parte | Segunda parte | Control | Cambia | Sustitución |
| ---: | --- | --- | --- | --- | ---: | --- |
| 0 | off | Nexa | apagá la luz de acá, porfa | phonetic | 1 | Nexia |
| 1 | off | Nexa, apagá | la luz del escritorio, haceme ese favor | negated | 1 | Nexa, no apagues |
| 2 | on | Nexa, prendeme | la luz de acá, por favor | ambiguous | 2 | la luz del escritorio o la de la cocina, no sé cuál |
| 3 | off | Nexa, apagame la luz | del escritorio, gracias | correction | 2 | no, pará, no la apagues |
| 4 | room_on | Nexa, encendé | el escritorio, porfa | negated | 1 | Nexa, no enciendas |
| 5 | room_off | Nexa, apagame el escritorio | porfa, que ya terminé | correction | 2 | no, mejor no lo apagues, dejá |
| 6 | yellow | Nexa, poneme la luz | del escritorio en amarillo | ambiguous | 2 | amarilla o violeta, no elegí todavía |
| 7 | yellow | Nexa, poné | amarilla la luz de acá | deferred | 2 | amarilla la luz de acá recién esta noche |
| 8 | forty | Nexa, poné la luz al cuarenta por ciento | en el escritorio, porfa | correction | 2 | no, esperá, dejala como estaba |
| 9 | time | Nexa | decime qué hora es ahora, por favor | quote | 1 | En el libreto decía Nexa |
| 10 | state | Nexa, ¿me decís | cómo está la luz del escritorio? | quote | 1 | Mi primo leyó la pregunta Nexa, ¿me decís |
| 11 | temperature | Nexa, decime | qué temperatura hace ahora, porfa | phonetic | 1 | Nexo, decime |

En la referencia escrita unir con coma y espacio los pares 0, 5 y 9,
también los controles 3 y 8. En el resto usar un espacio. Conservar la
puntuación interna. El encendido del escritorio requiere grupo y Cosmos
en ese orden. Al apagar se invierte el orden de esos dos dispositivos.
El color y el porcentaje requieren los parámetros exactos definidos por
`measure.expected_posts`. Las tres consultas siguen `measure.correct_reply`.

### Generación fijada

- Voces en este orden, con hablante y escala de duración. Usar
  `es_AR-daniela-high` (0, 1,00), `es_MX-ald-medium` (0, 0,88),
  `es_MX-claude-high` (0, 0,95) y `es_ES-sharvard-medium` (1, 1,10).
  Exigir 22.050 Hz declarados. Verificar los ocho archivos originales
  de `ROOT/assets/voices` antes y después con las huellas de
  `corpus.VOICE_HASHES` y `off_contrast_bank.CONFIG`. Usar únicamente
  el proveedor local CPU de un hilo y ambas escalas de ruido de Piper en
  cero. Reutilizar cada uno de los 35 fragmentos una vez sintetizado
  por voz, 140 síntesis en total.
- Sintetizar ambas partes por separado con `corpus.render` a 16 kHz,
  incluso para la pausa cero. Conservar desde la primera hasta la última
  muestra con magnitud estrictamente superior a 0,002, ambas inclusive.
  Preservar todo el interior. Ajustar cada parte a RMS 0,040 con pico
  máximo 0,40. Insertar 0, 320, 760 o 1.040 ms exactos de voz nula.
  La pausa de 760 ms cambia media trama la fase del regreso.
- Comparar `near` con las partes a su nivel original tras ese ajuste y
  `far` con ambas al 42 % y tres reflexiones a 19, 61 y 137 ms de la
  señal ya atenuada con ganancias 0,30, −0,16 y 0,09. Mezclar en float64
  sobre fondo continuo de RMS nominal 0,0005 y 0,0017 respectivamente.
  Usar PCG64 y el FIR normalizado de HF2 con semilla entera
  `2026121603 + 100 × voz + par`. El ruido base se alinea por posición
  absoluta en cada par e incluye márgenes y pausa. Las reflexiones pueden
  extenderse a la pausa o a la parte siguiente.
- Inicio directo en `32 × 1280 + (113 + 79 × voz + 277 × par) % 1280`.
  Mantener 137 ms para reflexiones y 66 cuadros de margen tras el final
  directo en ambos perfiles. Redondear la longitud hacia arriba a un
  múltiplo de 1.280 muestras. Exigir pico final inferior a 0,94,
  multiplicar por 32.768, redondear al par y convertir una sola vez a
  S16LE. Descartar el lote ante cuadros completos de cero digital.
  No imponer pulsos ni pasar etiquetas, intervalos, intención o frases
  a los detectores. Para comparar cierres, entregar al reconocedor los
  recortes de cada captura nativa. El modo con límites conocidos sólo
  sirve para estimar el techo de transcripción.

### Transporte y verificación

Desde el checkout limpio ejecutar en CPU una vez fijados los parámetros.

```sh
python -B tests-v2/voice_lab/endpoint_reserve.py "$L" "$L/ea3-bank-a"
```

Exigir raíz absoluta fuera de Git y salida nueva, hija directa con nombre
`ea3-[a-z0-9-]+`. Guardar únicamente 768 WAV mono a 16 kHz y
`manifest.jsonl`, en directorio 0700 y archivos 0600. Imprimir el SHA-256
del manifiesto al final. Repetir en un directorio distinto para comprobar
reproducibilidad antes del ensayo. Descartar un directorio incompleto.

Orden de anidación voz 0–3, ítem 0–23, pausa 0–3, perfil 0–1.
Los ítems 0–11 son los pedidos y los 12–23 sus controles en el mismo
orden. El ID usa `holdout-{80+voz}-{item:03d}-{2*índice_pausa+perfil}`.
El campo `split=holdout` permite el transporte por Rust y Python.
Distinguir siempre por `suite=ea3`, la grilla de 768 y la huella completa.
No mezclar con el banco holdout anterior ni modificar su validador.

El manifiesto es JSON compacto con claves ordenadas y LF por fila.
Además del esquema `nexa-synthetic-v1`, la voz en texto y los campos
habituales, incluir el par, el ítem, la categoría (`request` o la familia
de control), las huellas de pesos y configuración y el SHA-256 de la receta
que fija protocolo, voces, guiones, semillas y mezcla. En muestras absolutas
las partes directas ocupan `[onset, first_end)` y `[second_start, end)`.
La cota de cierre se evalúa contra la segunda parte completa.

Separar las 384 solicitudes y los 384 controles por pausa, voz, perfil y
par. Conservar pérdidas, activaciones ajenas, recortes anticipados,
respuestas, efectos, controles y duplicados, incluidos los casos que no
cruzan ningún umbral. Las 32 versiones por frase son observaciones
dependientes. Los resultados se limitan a síntesis y simulación.
