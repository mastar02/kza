# LP2 · Inicio de la voz al vencer un disparo sin habla

## Prerregistro experimental, 16 de diciembre de 2026

Sobre `9c38fd3f46df762b779426e96e56a6389c668f0a`, probar si un pulso
primario sin habla puede apropiarse de la siguiente frase o quitarle el
comienzo incluso cuando llega después un pico propio inequívoco.
[LP1](LATE_PRESSURE_RESULTS.md) ubicaba el segundo cruce. En sus 1.147
posiciones ya había actividad de voz entre los picos. Aquí se fija el
primer cuadro de voz y se varía también el retardo del segundo cruce.

La predicción previa procede de `endpoint.rs` (199–235 y 295–320) y
`runtime.rs` (2530–2557 y 2600–2697) en `crates/nexa-audiod/src`.
El cuadro del disparo se almacena antes de contar tiempo de escucha.
Los 2.500 ms se alcanzan con el cuadro posterior 32, a los 2.560 ms.
Al empezar en +30 ya caben tres cuadros de voz. En +31 o +32 faltan
uno o dos cuadros para confirmar. El segundo pico propuesto no coincide
con el primer cuadro vocal. Preveo que el disparo previo puede publicar
por sí solo hasta +30, que en +31 y +32 peligra el comienzo del nombre
aunque se entregue el cuerpo y que desde +33 queda libre el nuevo inicio.
Estas predicciones no son aserciones del resultado experimental.

## Señal y controles cerrados

- Cada recorrido usa 128 cuadros de 80 ms de PCM mono f32 a 16 kHz.
  El índice 32, desde cero, es el ancla. Un brazo recibe score 0,99
  únicamente en ese cuadro de fondo y su control recibe 0. El umbral es
  0,40. El pulso alto es una prueba de estrés, sin estimar su frecuencia
  doméstica. No se siembran rechazos ni se modifica el historial.
- El primer cuadro de habla empieza a 24, 28, 29, 30, 31, 32, 33, 34,
  35, 38 o 42 cuadros del ancla. Se representan nombre, verbo y objeto
  con seis cuadros cada uno, todos de VAD 0,95 y RMS respectivo 1/16,
  1/32 y 3/64. Entre nombre y verbo se insertan cero o tres cuadros
  (240 ms) de fondo. El fondo tiene RMS 0,001 y VAD cero también en
  prefijo, ancla y cola. Marcas de signo relativas al inicio identifican
  inequívocamente el PCM de cada cuadro sin alterar la magnitud.
- El cruce propio tiene score 0,90 al completar el quinto u octavo cuadro
  desde el inicio (400 o 640 ms de audio, índices relativos +4 y +7).
  En la variante con pausa, **+7 cae en el segundo cuadro de la pausa**
  entre +6 y +8 inclusive. Los demás scores son cero. La misma onda
  conserva además el contraste sin cruce propio para ver si el pulso
  basta por sí solo. El marcador de nombre permanece en esa onda.
- Son 2 formas × 11 distancias × 3 retardos incluido el ausente × 2
  brazos = 132 recorridos. Se agregan cuatro de fondo puro con las
  cuatro combinaciones de pulso y cruce tardío (+42 y retardo 8 o 0).
  Total de 136 filas, 88 de contraste principal. Repetir los 136 casos
  invirtiendo el orden de brazos y exigir identidad de observaciones.

## Ejecución y validez

Desde la raíz del checkout, en Linux como usuario de desarrollo.

```sh
cargo test --locked -p nexa-audiod --features voice-lab --test capture_pressure -- --ignored --nocapture
```

Usar en memoria el mismo recorrido de `tests/late_pressure/replay.rs`
de nexa-audiod, con fuente y dos motores sintéticos. Cada brazo empieza
con sala, servicio, cola y guard nuevos, sin escucha de continuación.
El reloj de duración usa las muestras completas aceleradas. La barrera
del anillo drena después del último cuadro sin provocar otra inferencia.
Se comprueba identidad de PCM recibido, hash de todos los pares VAD y
score, una observación del guard normal por cuadro y correspondencia de
selecciones, entregas y tramos exactos del PCM original. Bloqueos, pérdidas
de cola, relevo, discrepancias de cronología, faltantes de cuadros o
diferencias en la repetición invalidan la medición. También la invalidan
una entrega sin ningún cruce, una entrega de fondo puro, un vencimiento
de fondo fuera de +32 respecto de cada pico o un control vocal con cruce
propio y sin pulso que no conserve una única frase completa sin corte.

La salida propia son 136 filas de enteros separadas por espacios, sin
cabecera, en orden de forma, distancia, retardo y luego pulso. Se emite
después de validar la repetición. Cada fila contiene 30 columnas.

| Columnas | Definición |
| --- | --- |
| 1–5 | Forma (0 corrida, 1 con pausa, 2 fondo), distancia, retardo (0 ausente, 5 u 8), pulso (0/1), cuadros procesados |
| 6–13 | Dos posiciones por evento, en orden detección, NoSpeech, IncompleteAtMax y selección. Cuadros relativos al ancla, −1 si falta |
| 14 | Publicaciones, de 0 a 2 |
| 15–22 | Primera publicación. Pico (1 pulso, 2 propio), inicio inclusivo y fin exclusivo en muestras relativos al inicio de voz, marca de corte, presencia de la primera muestra de voz, muestras conservadas de nombre, verbo y objeto |
| 23–30 | Segunda publicación con las mismas definiciones. Ocho ceros por publicación ausente |

Contrastar dentro de cada par cobertura del inicio, nombre completo
(7.680 muestras), cuerpo completo (7.680 por componente), marca de corte,
pico que originó cada entrega, ausencia y doble publicación. Una frase
completa exige los tres tramos en la misma publicación. No se unen
recortes. Se distinguen pérdidas del prefijo sin marca, publicaciones del
pulso sin cruce propio y las dos entregas de una onda. Se trata de marcas
sintéticas con energía y VAD controlados. No contienen fonemas ni prueban
reconocimiento de palabras, latencia de pared, duplicación de acciones,
permisos ni efectividad en casa. Se excluyen ASR, dispositivos, Home
Assistant, producción y material privado.
