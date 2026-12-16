# LP5-B · Dos entregas de una misma onda en la casa simulada

## Protocolo propuesto el 16 de diciembre de 2026

Medir si dos recortes publicados en un mismo recorrido de
[LP4](ONSET_PRESSURE.md) provocan efectos, propuestas, respuestas o
duplicados al recorrer Brain en orden. Conservar ambas entregas aunque
la primera sea rechazada. El experimento está limitado al test ignorado
`session::synthetic_voice_sessions`, sin instalaciones, datos domésticos,
dispositivos reales ni cambios de autorización. No abre la reserva ciega.

### Entrada cerrada

Usar `NEXA_LAB_POLICY=onset` exclusivamente con los 37 pares físicos.
Las políticas anteriores conservan su grilla `tune-90`. Cada invocación
recibe un JSONL de 74 objetos en orden fijo, sin cabecera ni líneas vacías.
Cada ID se repite exactamente dos veces con `clip` 0 y 1, desde
`guard-94-000` hasta `guard-94-017` y luego desde `holdout-94-018` hasta
`holdout-94-036`. Validar el lote entero antes de levantar la simulación.

- Mantener la validación común `nexa-synthetic-v1`. Exigir las quince
  claves `schema id clip kind score solo rms samples shadow leading_speech_cut
  command_tail reads start end paired_source`. Cada fila es un mando
  primario de tipo 1 con `solo=true`, sin sombra (`shadow=""`), puntuación
  primaria al menos 0,40 y marca de corte booleana explícita de LP4.
- Los intervalos a 16 kHz en la señal extendida son `[start,end)`, ambos
  límites múltiplos de 1280 muestras, longitud positiva igual a `samples`.
  El segundo comienza en el final del primero o después. No cerrar un
  hueco, repetir audio ni rellenar el último cuadro.
- `reads` contiene un objeto con `text avg_logprob compression_ratio
  no_speech_prob` de la lectura Turbo ya congelada, con métricas finitas,
  razón de compresión no negativa y probabilidad entre cero y uno.
  No facilitar otra lectura si el motor solicita una verificación.
- `paired_source` contiene exactamente `method index origin pulse run pcm`.
  El método es `onset` y el índice global es entero de 0 a 36. El ID
  original usa el mismo banco, un dígito de voz, tres del enunciado y
  uno del perfil. En guard se admiten voces 0–2 y enunciados 000–047.
  En holdout se admiten voces 0–1 y enunciados 000–034. Perfiles 0–3.
  `pulse` es la posición positiva en cuadros desde el prefijo, previa al
  fin de la pareja. `run` es el índice de recorrido 1–6. Esos cinco
  campos coinciden entre ambos recortes. No se puede repetir otra pareja
  con igual origen y recorrido o igual origen y pulso. `pcm` es el SHA-256
  del recorte f32le en 64 dígitos hexadecimales minúsculos, distinto
  dentro de cada pareja. No deduplicar recortes entre recorridos.
- Las huellas y la pertenencia efectiva a LP4 se verifican externamente.
  Controlar allí las 30 ondas, los 35 pares contiguos y los dos huecos de
  33 280 muestras. El test comprueba estructura y vínculos internos.
  Un hash bien formado no demuestra procedencia ni confirma el corte.

### Diseño contrafactual y salida

Cruzar `unknown`, `quiet` y `continued` para `command_tail` de cada posición.
Cada una de las nueve combinaciones requiere una invocación independiente
con el mismo par ordenado de colas en las 37 sesiones. Mantener iguales
todos los demás datos. Estas respuestas del doble son hipótesis. LP4 no
observó la cola de cada recorte.

Para cada combinación ejecutar `NEXA_LAB_TREATMENT=single` y `repeat`,
en cada caso sin definir `NEXA_LAB_SUGGESTION` o con `turn_on` o
`turn_off`. Fijar `NEXA_LAB_CONCURRENCY=4` y rutas externas a Git en
`NEXA_LAB_DECISIONS` (entrada sintética) y `NEXA_LAB_RECEIPTS` (salida
nueva). Usar el mismo filtro en las 54 celdas.

```sh
cargo test --locked -p nexa-brain --test voice_lab -- --ignored --exact session::synthetic_voice_sessions
```

Cada sesión arranca con lámpara, Cosmos y aire apagados en la misma casa
de prueba de escritorio. WireMock y los dobles locales reciben el mismo
tráfico que en el simulador existente. La entrega usa PCM de ceros con
la longitud indicada, sin inferencia acústica. El reloj virtual avanza al
fin de cada intervalo. La marca de activación del paquete sigue la
convención del simulador, como máximo dos segundos después del inicio.
El estado se comparte dentro de la pareja. Cada recorte tiene su propio
ID. La reentrega inmediata reutiliza el paquete y el ID de ese recorte.

Conservar los recibos habituales, las huellas de entrada y paquete,
los cambios de estado, comprobaciones de cola y llamadas al modelo.
Solo aceptar 37 informes completos, con dos entregas por informe en
`single` o cuatro en `repeat`. Distinguir efectos reales del doble,
propuestas y respuestas. Una segunda entrega distinta puede tener efectos
aunque una reentrega con el mismo ID se descarte. No atribuir las tasas a
la casa ni tratar las colas, voces o recorridos compartidos como muestras
independientes. Ningún resultado promueve por sí solo una política.
